package com.example.handyevent

import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class DagrQnnContextCacheTest {
    @get:Rule val temp = TemporaryFolder()

    @Test fun cacheIdentityIncludesModelContentsRuntimeAndCompileSettings() {
        val model=temp.newFile("model.onnx").also { it.writeText("weights-a") }
        val file=File(temp.root,"context.onnx")
        fun cache(runtime: String="device/runtime-a", settings: String="strict-fp16") =
            DagrQnnContextCache(file,model,runtime,settings)
        val original=cache()
        assertFalse(original.matches())
        file.writeText("compiled-context")
        assertFalse(original.matches()) // unkeyed old cache is not trusted
        original.publishIdentity()
        assertTrue(cache().matches())
        assertFalse(cache("device/runtime-b").matches())
        assertFalse(cache(settings="non-strict-fp16").matches())
        model.writeText("weights-b") // same path and same size still changes identity
        assertFalse(cache().matches())
        original.invalidate()
        assertFalse(file.exists())
        assertTrue(model.exists())
        assertFalse(File(file.path+".identity").exists())
    }

    @Test(expected=IllegalArgumentException::class)
    fun cacheCannotUseTheModelFile() {
        val model=temp.newFile("model.onnx")
        DagrQnnContextCache(model,model,"runtime","settings")
    }

    @Test(expected=IllegalArgumentException::class)
    fun cacheIdentityCannotUseTheModelFile() {
        val model=temp.newFile("context.identity")
        DagrQnnContextCache(File(temp.root,"context"),model,"runtime","settings")
    }
}
