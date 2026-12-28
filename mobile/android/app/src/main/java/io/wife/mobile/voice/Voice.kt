package io.wife.mobile.voice

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import android.os.Build
import io.wife.mobile.link.Session
import kotlin.concurrent.thread

/** Call downlink and microphone are independent. On character switch, discard only unplayed downlink audio. */
internal class VoiceFrames {
    data class Frame(val generation: Long, val packet: ByteArray?)
    private val frames = mutableMapOf<Int, ByteArray>()
    private var next = -1
    private var firstAt = 0L
    private var last = -1
    private var through = -1
    private var missing = 0
    @Volatile var generation = 0L
        private set

    @Synchronized fun discard() {
        if (last >= 0) through = last
        next = -1
        missing = 0
        frames.clear()
        generation++
    }

    @Synchronized fun add(seq: Int, data: ByteArray, now: Long) {
        if (through >= 0 && ((seq - through) and 0xffff) !in 1..32767) return
        if (next >= 0 && ((seq - next) and 0xffff) >= 0x8000) return
        if (frames.isEmpty()) firstAt = now
        if (last < 0 || ((seq - last) and 0xffff) in 1..32767) last = seq
        frames[seq] = data
        if (frames.size > 32) frames.remove(frames.keys.maxBy { (last - it) and 0xffff })
    }

    @Synchronized fun take(now: Long): Frame? {
        if (next < 0) {
            if (frames.isEmpty() || (frames.size < 4 && now - firstAt <= 100)) return null
            next = frames.keys.maxBy { (last - it) and 0xffff }
            through = -1
        }
        if (frames.size > 12) {
            val oldest = frames.keys.sortedByDescending { (last - it) and 0xffff }
            oldest.dropLast(4).forEach { frames.remove(it) }
            next = oldest[oldest.size - 4]
        }
        val packet = frames.remove(next)
        if (packet != null) missing = 0
        else if (++missing > 3) {
            missing = 0
            next = -1
            return null
        }
        next = (next + 1) and 0xffff
        return Frame(generation, packet)
    }
}

/** The phone as his microphone and her speaker during a call (protocol.md audio encoding). The system's echo canceller keeps
 *  her voice from the speaker out of the microphone. */
class Voice(context: Context, private val session: Session, private val playbackOnly: Boolean = false) {
    private val audio = context.getSystemService(AudioManager::class.java)
    private val frames = VoiceFrames()
    @Volatile private var running = false
    @Volatile var muted = false
    @Volatile var speaker = true
        set(value) { field = value; if (running) route() }

    fun start() {
        running = true
        if (!playbackOnly) {
            audio.mode = AudioManager.MODE_IN_COMMUNICATION
            route()
            thread(name = "microphone", isDaemon = true) { microphone() }
        }
        thread(name = "her-voice", isDaemon = true) { play() }
    }

    fun stop() {
        running = false
        if (!playbackOnly) {
            if (Build.VERSION.SDK_INT >= 31) audio.clearCommunicationDevice()
            audio.mode = AudioManager.MODE_NORMAL
        }
    }

    /** A headset when there is one, else the loudspeaker or the earpiece as he chose. */
    private fun route() {
        if (Build.VERSION.SDK_INT >= 31) {
            val devices = audio.availableCommunicationDevices
            val headset = devices.firstOrNull {
                it.type in setOf(AudioDeviceInfo.TYPE_BLUETOOTH_SCO, AudioDeviceInfo.TYPE_BLE_HEADSET,
                                 AudioDeviceInfo.TYPE_WIRED_HEADSET, AudioDeviceInfo.TYPE_USB_HEADSET)
            }
            val wanted = if (speaker) AudioDeviceInfo.TYPE_BUILTIN_SPEAKER else AudioDeviceInfo.TYPE_BUILTIN_EARPIECE
            (headset ?: devices.firstOrNull { it.type == wanted })?.let { audio.setCommunicationDevice(it) }
        } else {
            @Suppress("DEPRECATION")
            audio.isSpeakerphoneOn = speaker
        }
    }

    // -- his microphone: 16 kHz, 20 ms frames --
    private fun microphone() {
        val size = maxOf(AudioRecord.getMinBufferSize(16000, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT),
                         320 * 2 * 4)
        @Suppress("MissingPermission")                       // asked before the call starts
        val record = AudioRecord(MediaRecorder.AudioSource.VOICE_COMMUNICATION, 16000, AudioFormat.CHANNEL_IN_MONO,
                                 AudioFormat.ENCODING_PCM_16BIT, size)
        if (AcousticEchoCanceler.isAvailable()) AcousticEchoCanceler.create(record.audioSessionId)?.enabled = true
        if (NoiseSuppressor.isAvailable()) NoiseSuppressor.create(record.audioSessionId)?.enabled = true
        val encoder = Opus.encoder(16000, 24000, true)
        val pcm = ShortArray(320)
        record.startRecording()
        while (running && !session.closed) {
            var got = 0
            while (got < pcm.size) {
                val n = record.read(pcm, got, pcm.size - got)
                if (n <= 0) break
                got += n
            }
            if (got == pcm.size) Opus.encode(encoder, pcm)?.let(session::audio)
        }
        record.stop()
        record.release()
        Opus.free(encoder, true)
    }

    // -- her voice: 48 kHz frames through a small jitter buffer --
    fun heard(seq: Int, frame: ByteArray) {
        frames.add(seq, frame, android.os.SystemClock.elapsedRealtime())
    }

    fun discardPlayback() = frames.discard()

    private fun play() {
        val size = maxOf(AudioTrack.getMinBufferSize(48000, AudioFormat.CHANNEL_OUT_STEREO, AudioFormat.ENCODING_PCM_16BIT),
                         960 * 2 * 2 * 4)
        val track = AudioTrack.Builder()
            .setAudioAttributes(AudioAttributes.Builder()
                                    .setUsage(if (playbackOnly) AudioAttributes.USAGE_MEDIA else AudioAttributes.USAGE_VOICE_COMMUNICATION)
                                    .setContentType(if (playbackOnly) AudioAttributes.CONTENT_TYPE_MUSIC else AudioAttributes.CONTENT_TYPE_SPEECH).build())
            .setAudioFormat(AudioFormat.Builder().setSampleRate(48000).setChannelMask(AudioFormat.CHANNEL_OUT_STEREO)
                                .setEncoding(AudioFormat.ENCODING_PCM_16BIT).build())
            .setBufferSizeInBytes(size)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()
        var decoder = Opus.decoder(48000, 2)
        var generation = frames.generation
        track.play()
        while (running && !session.closed) {
            val frame = frames.take(android.os.SystemClock.elapsedRealtime())
            if (generation != frames.generation) {
                generation = frames.generation
                track.pause()
                track.flush()
                Opus.free(decoder, false)
                decoder = Opus.decoder(48000, 2)
                track.play()
            }
            if (frame == null) { Thread.sleep(5); continue }
            if (frame.generation != generation) continue
            val pcm = Opus.decode(decoder, frame.packet, 960, 2)
            if (frame.generation != frames.generation) continue
            track.setVolume(if (muted) 0f else 1f)
            track.write(pcm, 0, pcm.size)                    // blocks: plays in real time
        }
        track.stop()
        track.release()
        Opus.free(decoder, false)
    }
}
