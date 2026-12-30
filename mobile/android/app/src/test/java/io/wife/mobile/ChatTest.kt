package io.wife.mobile

import io.wife.mobile.voice.VoiceFrames

import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class ChatTest {
    @get:Rule val temporary = TemporaryFolder()
    private val samples = javaClass.classLoader!!.getResourceAsStream("test_samples.json")!!
        .bufferedReader(Charsets.UTF_8).use { JSONObject(it.readText()).getJSONObject("chat") }

    @Test
    fun unreadableHistoryMustNotBeOverwritten() {
        val folder = temporary.newFolder("broken")
        val index = File(folder, "chat.json")
        index.writeText("{")
        val chat = Chat(folder)
        val failure = runCatching { chat.add(Item("m", true, 1, "text", "hi")) }.exceptionOrNull()
        assertTrue(failure is java.io.IOException)
        assertEquals("{", index.readText())
    }

    @Test
    fun blankIdHistorySetsReadErrorWithoutCrashingOrOverwriting() {
        val folder = temporary.newFolder("blank-id")
        val index = File(folder, "chat.json")
        val raw = """{"items":[{"id":"   ","his":true,"t":1,"kind":"text","text":"hi"}]}"""
        index.writeText(raw)
        val chat = Chat(folder)
        assertTrue(chat.items.isEmpty())
        val failure = runCatching { chat.add(Item("m", true, 2, "text", "next")) }.exceptionOrNull()
        assertTrue(failure is java.io.IOException)
        assertEquals(raw, index.readText())
    }

    @Test
    fun liveReplyRejectsEarlierTurnsBeatsAndCharacters() {
        val order = ReplyOrder()
        fun receive(id: Int, follow: Boolean = false, final: Boolean = false, role: String = "B",
                    type: String = "reply") = order.accept(
            JSONObject().put("type", type).put("turn", id).put("follow_beat", follow)
                .put("final", final).put("character", role), "B"
        )
        assertTrue(receive(8))
        assertTrue(receive(8, follow = true))
        assertTrue(!receive(8) && !receive(8, final = true))
        assertTrue(!receive(99, role = "A"))
        assertTrue(receive(8, follow = true, final = true))
        assertTrue(!receive(8, follow = true))
        assertTrue(receive(9))
        assertTrue(!receive(8, final = true) && !receive(8, type = "cancel") && !receive(8, type = "her"))
        assertTrue(!order.accept(JSONObject().put("type", "reply"), "B"))
        assertTrue(receive(9, type = "cancel"))
        assertTrue(!receive(9) && receive(10))
        assertTrue(receive(10, type = "her") && !receive(10))
        assertTrue(ReplyOrder().accept(JSONObject().put("type", "reply").put("turn", 1), "B"))
    }

    @Test
    fun stoppedCallDropsOldAndReorderedPacketsAcrossSequenceWrap() {
        val frames = VoiceFrames()
        for (seq in listOf(65533, 65534, 0, 65535)) frames.add(seq, byteArrayOf(9), 0)
        val alreadyDecoding = frames.take(1)!!
        frames.discard()
        assertTrue(alreadyDecoding.generation != frames.generation)
        for (seq in listOf(65534, 65535, 0)) frames.add(seq, byteArrayOf(8), 2)
        assertEquals(null, frames.take(300))
        frames.add(1, byteArrayOf(7), 330)
        assertEquals(null, frames.take(350))
        assertArrayEquals(byteArrayOf(7), frames.take(440)!!.packet)
        frames.discard()
        assertEquals(null, frames.take(650))
    }

    @Test
    fun downlinkJitterQueueKeepsTheNewestFourAfterALongGap() {
        val frames = VoiceFrames()
        for (seq in 1..4) frames.add(seq, byteArrayOf(1), 0)
        frames.take(0)
        for (seq in 50..80) frames.add(seq, byteArrayOf(seq.toByte()), 1)
        for (seq in 77..80) assertArrayEquals(byteArrayOf(seq.toByte()), frames.take(2)!!.packet)
        repeat(3) { assertEquals(null, frames.take(3)!!.packet) }
        assertEquals(null, frames.take(4))
    }

    @Test
    fun rejectedMessageIsNotResentAfterRestart() {
        val folder = temporary.newFolder("phone")
        val chat = Chat(folder)
        chat.add(Item("m1", true, 1000, "voice", "", pending = true))
        chat.update("m1") { it.copy(pending = false, deliveryError = "forbidden") }
        val row = Chat(folder).items.single()
        assertEquals(false, row.pending)
        assertEquals("forbidden", row.deliveryError)
    }

    @Test
    fun connectionDoesNotDependOnPlaybackOrAvatar() {
        val screen = Screen(connected = true, awake = false, muted = true, avatarId = "new")
        assertEquals(R.string.status_connected, screen.connectionStatus)
        assertEquals("", screen.cachedAvatarId)
        assertEquals(R.string.status_connected, screen.copy(sleeping = true, connecting = true).connectionStatus)
        assertEquals(R.string.status_connecting, Screen(connecting = true).connectionStatus)
        assertEquals(R.string.status_disconnected, Screen().connectionStatus)
    }

    @Test
    fun chatsAreKeptPerCharacterWithMonotonicTimes() {
        val roles = File(temporary.root, "characters")
        val first = File(roles, Chat.characterKey(samples.getString("role_id"))!!)
        assertEquals(samples.getString("role_key"), first.name)
        assertEquals(null, Chat.characterKey(""))
        assertEquals(null, Chat.characterKey("   "))
        val chat = Chat(first)
        assertTrue(chat.items.isEmpty())
        chat.add(Item("from-her", false, 2000, "text", samples.getString("from_her")))
        chat.add(Item("from-him", true, 1990, "text", samples.getString("from_him")))
        val emptyIdFailure = runCatching { chat.add(Item("   ", true, 2010, "text", "bad")) }.exceptionOrNull()
        assertTrue(emptyIdFailure is IllegalArgumentException)
        assertEquals(listOf("from-her", "from-him"), Chat(first).items.map { it.id })
        assertEquals(2001L, Chat(first).items.last().t)
        assertTrue(Chat(File(roles, Chat.characterKey("second")!!)).items.isEmpty())
    }
}
