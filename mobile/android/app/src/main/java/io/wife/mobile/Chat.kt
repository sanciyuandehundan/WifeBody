package io.wife.mobile

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.file.Files
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.security.MessageDigest

/** One line in the conversation with her (protocol.md message): his words, voice messages and photos, and hers. His wait
 *  as ``pending`` until the computer says it has them. */
data class Item(
    val id: String,
    val his: Boolean,
    val t: Long,
    val kind: String,                       // text, voice or photo
    val text: String,                       // typed or said; under his voice what she heard, with hers what she said
    val ms: Int = 0,
    val pending: Boolean = false,
    val heard: Boolean? = null,             // his voice message: null not heard yet, false not his voice
    val link: String = "",                  // hers: a video she wants him to see, ``text`` its title
    val deliveryError: String = "",
) {
    fun json(): JSONObject = JSONObject().put("id", id).put("his", his).put("t", t).put("kind", kind).put("text", text)
        .put("ms", ms).put("pending", pending).put("heard", heard ?: JSONObject.NULL).put("link", link)
        .put("deliveryError", deliveryError)

    companion object {
        fun of(o: JSONObject): Item {
            val id = o.getString("id").trim()
            require(id.isNotEmpty()) { "Message id must not be empty" }
            return Item(
                id, o.getBoolean("his"), o.getLong("t"), o.getString("kind"),
                o.optString("text"), o.optInt("ms"), o.optBoolean("pending"),
                if (o.isNull("heard")) null else o.getBoolean("heard"),
                o.optString("link"), o.optString("deliveryError"),
            )
        }
    }
}

/** One character's conversation, with recordings and photos beside chat.json. */
class Chat(private val folder: File) {
    private val list = mutableListOf<Item>()
    val key: String get() = folder.name

    private var readError: java.io.IOException? = null

    init {
        val saved = File(folder, "chat.json")
        try {
            if (saved.exists()) {
                val array = JSONObject(saved.readText()).getJSONArray("items")
                val history = List(array.length()) { Item.of(array.getJSONObject(it)) }
                list.addAll(history)
            }
        } catch (e: org.json.JSONException) {
            readError = java.io.IOException("Invalid chat history format; original file preserved", e)
        } catch (e: IllegalArgumentException) {
            readError = java.io.IOException("Invalid chat history format; original file preserved", e)
        } catch (e: java.io.IOException) {
            readError = e
        }
    }

    @get:Synchronized val items: List<Item> get() = list.toList()

    @Synchronized fun has(id: String) = list.any { it.id == id }

    private fun safeFile(id: String, ext: String): File {
        val safe = id.replace('/', '_').replace('\\', '_').replace("..", "_").trim().take(96)
        require(safe.isNotEmpty()) { "Message id must not be empty" }
        return File(folder, "$safe.$ext")
    }

    @Synchronized
    fun add(item: Item, voice: ByteArray? = null, photo: ByteArray? = null): Item {
        readError?.let { throw it }
        require(item.id.trim().isNotEmpty()) { "Message id must not be empty" }
        folder.mkdirs()
        voice?.let { safeFile(item.id, "opus").writeBytes(it) }
        photo?.let { safeFile(item.id, "jpg").writeBytes(it) }
        val previous = list.lastOrNull()
        val appended = if (previous != null && item.t <= previous.t) item.copy(t = previous.t + 1) else item
        list += appended
        try {
            save()
        } catch (e: java.io.IOException) {
            list.removeAt(list.lastIndex)
            throw e
        }
        return appended
    }

    @Synchronized
    fun update(id: String, voice: ByteArray? = null, change: (Item) -> Item) {
        if (id.isBlank()) return
        val at = list.indexOfFirst { it.id == id }
        if (at < 0) return
        voice?.let { safeFile(id, "opus").writeBytes(it) }
        list[at] = change(list[at])
        save()
    }

    fun voice(id: String): ByteArray? = if (id.isBlank()) null else safeFile(id, "opus").takeIf { it.exists() }?.readBytes()
    fun photo(id: String): ByteArray? = if (id.isBlank()) null else safeFile(id, "jpg").takeIf { it.exists() }?.readBytes()

    private fun save() {
        val file = File(folder, "chat.json.new")
        file.writeText(JSONObject().put("items", JSONArray(list.map { it.json() })).toString())
        Files.move(file.toPath(), File(folder, "chat.json").toPath(), ATOMIC_MOVE)
    }

    companion object {
        fun characterKey(character: String): String? {
            val trimmed = character.trim()
            if (trimmed.isEmpty()) return null
            val identity = "id:$trimmed"
            return MessageDigest.getInstance("SHA-256").digest(identity.toByteArray()).take(8).joinToString("") { "%02x".format(it) }
        }
    }
}
