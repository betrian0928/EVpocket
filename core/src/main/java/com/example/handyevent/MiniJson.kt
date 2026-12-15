package com.example.handyevent

/**
 * Tiny JSON reader/writer helpers for the editor's sidecar files.
 *
 * `org.json` is an Android framework class whose JVM stub throws, and the sidecar format is
 * small and ours, so a 100-line parser keeps [LayerSet] testable on the JVM. Objects become
 * `Map<String, Any?>`, arrays `List<Any?>`, numbers `Long` when integral and `Double` otherwise.
 * Public since the desktop reads its supplier manifest with it too.
 */
object MiniJson {

    fun parse(text: String): Any? {
        val parser = Parser(text)
        val value = parser.value()
        parser.skipWhitespace()
        require(parser.pos == text.length) { "trailing characters at ${parser.pos}" }
        return value
    }

    fun quote(s: String): String {
        val sb = StringBuilder(s.length + 2)
        sb.append('"')
        for (ch in s) {
            when (ch) {
                '"' -> sb.append("\\\"")
                '\\' -> sb.append("\\\\")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                '\b' -> sb.append("\\b")
                '\u000C' -> sb.append("\\f")
                else -> if (ch < ' ') sb.append(String.format("\\u%04x", ch.code)) else sb.append(ch)
            }
        }
        sb.append('"')
        return sb.toString()
    }

    @Suppress("UNCHECKED_CAST")
    fun obj(value: Any?): Map<String, Any?> =
        value as? Map<String, Any?> ?: throw IllegalArgumentException("expected object")

    fun list(value: Any?): List<Any?> =
        value as? List<Any?> ?: throw IllegalArgumentException("expected array")

    fun long(value: Any?, default: Long): Long = when (value) {
        is Long -> value
        is Double -> value.toLong()
        else -> default
    }

    fun int(value: Any?, default: Int): Int = long(value, default.toLong()).toInt()

    fun bool(value: Any?, default: Boolean): Boolean = value as? Boolean ?: default

    fun string(value: Any?, default: String): String = value as? String ?: default

    private class Parser(private val text: String) {
        var pos = 0

        fun skipWhitespace() {
            while (pos < text.length && text[pos].isWhitespace()) pos++
        }

        fun value(): Any? {
            skipWhitespace()
            require(pos < text.length) { "unexpected end of JSON" }
            return when (val ch = text[pos]) {
                '{' -> obj()
                '[' -> arr()
                '"' -> str()
                't' -> literal("true", true)
                'f' -> literal("false", false)
                'n' -> literal("null", null)
                else -> if (ch == '-' || ch.isDigit()) number()
                else throw IllegalArgumentException("unexpected '$ch' at $pos")
            }
        }

        private fun literal(word: String, result: Any?): Any? {
            require(text.startsWith(word, pos)) { "bad literal at $pos" }
            pos += word.length
            return result
        }

        private fun obj(): Map<String, Any?> {
            val out = LinkedHashMap<String, Any?>()
            pos++ // {
            skipWhitespace()
            if (pos < text.length && text[pos] == '}') { pos++; return out }
            while (true) {
                skipWhitespace()
                require(pos < text.length && text[pos] == '"') { "expected key at $pos" }
                val key = str()
                skipWhitespace()
                require(pos < text.length && text[pos] == ':') { "expected ':' at $pos" }
                pos++
                out[key] = value()
                skipWhitespace()
                require(pos < text.length) { "unterminated object" }
                when (text[pos]) {
                    ',' -> pos++
                    '}' -> { pos++; return out }
                    else -> throw IllegalArgumentException("expected ',' or '}' at $pos")
                }
            }
        }

        private fun arr(): List<Any?> {
            val out = ArrayList<Any?>()
            pos++ // [
            skipWhitespace()
            if (pos < text.length && text[pos] == ']') { pos++; return out }
            while (true) {
                out.add(value())
                skipWhitespace()
                require(pos < text.length) { "unterminated array" }
                when (text[pos]) {
                    ',' -> pos++
                    ']' -> { pos++; return out }
                    else -> throw IllegalArgumentException("expected ',' or ']' at $pos")
                }
            }
        }

        private fun str(): String {
            pos++ // opening quote
            val sb = StringBuilder()
            while (true) {
                require(pos < text.length) { "unterminated string" }
                val ch = text[pos++]
                when (ch) {
                    '"' -> return sb.toString()
                    '\\' -> {
                        require(pos < text.length) { "bad escape" }
                        when (val esc = text[pos++]) {
                            '"' -> sb.append('"')
                            '\\' -> sb.append('\\')
                            '/' -> sb.append('/')
                            'b' -> sb.append('\b')
                            'f' -> sb.append('\u000C')
                            'n' -> sb.append('\n')
                            'r' -> sb.append('\r')
                            't' -> sb.append('\t')
                            'u' -> {
                                require(pos + 4 <= text.length) { "bad unicode escape" }
                                sb.append(text.substring(pos, pos + 4).toInt(16).toChar())
                                pos += 4
                            }
                            else -> throw IllegalArgumentException("bad escape '\\$esc'")
                        }
                    }
                    else -> sb.append(ch)
                }
            }
        }

        private fun number(): Any {
            val start = pos
            if (text[pos] == '-') pos++
            var isDouble = false
            while (pos < text.length) {
                val c = text[pos]
                if (c.isDigit()) pos++
                else if (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') { isDouble = true; pos++ }
                else break
            }
            val raw = text.substring(start, pos)
            if (!isDouble) raw.toLongOrNull()?.let { return it }
            return raw.toDouble()
        }
    }
}
