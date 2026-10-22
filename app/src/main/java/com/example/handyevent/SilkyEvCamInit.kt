package com.example.handyevent

import android.hardware.usb.UsbDeviceConnection
import android.hardware.usb.UsbEndpoint
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder

private const val INIT_TAG = "CameraInit"

class SilkyEvCamInit(
    private val conn: UsbDeviceConnection,
    private val cmdOut: UsbEndpoint,   // EP 0x02 OUT — send commands
    private val cmdIn: UsbEndpoint     // EP 0x82 IN  — receive command responses
) {
    private val rxBuf = ByteArray(256)

    fun runInit(): Boolean {
        Log.d(INIT_TAG, "Starting camera init")
        phase1Handshake()
        phase2CoreInit()
        Log.d(INIT_TAG, "Writing bias LUT...")
        var addr = 0x6800
        while (addr <= 0x6b94) { sendDrain(regWrite(addr, 0x08080808.toInt())); addr += 4 }
        Log.d(INIT_TAG, "Writing gamma LUT...")
        for (i in 0 until 512) {
            val gval = ((2 * i + 1) shl 16) or (2 * i)
            sendDrain(regWrite(0x6400 + i * 4, gval))
        }
        phase5Activate()
        Log.d(INIT_TAG, "Init complete")
        return true
    }

    private fun phase1Handshake() {
        Log.d(INIT_TAG, "Phase 1: Handshake")
        sendDrain(byteArrayOf(0x79, 0, 0, 0, 0, 0, 0, 0))
        sendDrain(byteArrayOf(0x7a, 0, 0, 0, 0, 0, 0, 0))
        sendDrain(byteArrayOf(0x72, 0, 0, 0, 0, 0, 0, 0))
        sendDrain(byteArrayOf(0, 0, 1, 0, 0, 0, 0, 0))
        sendDrain(byteArrayOf(3, 0, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0))
        sendDrain(byteArrayOf(1, 0, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0))
        sendDrain(regRead(0x14))
        sendDrain(regRead(0x0000f128.toInt()))
    }

    private fun phase2CoreInit() {
        Log.d(INIT_TAG, "Phase 2: Core init")
        val writes = arrayOf(
            0x00000004.toInt() to 0xf0005042.toInt(),
            0x0000002c.toInt() to 0x0022c324.toInt(),
            0x00009028.toInt() to 0x00000002.toInt(),
            0x00009008.toInt() to 0x00000644.toInt(),
            0x0000b000.toInt() to 0x000002f8.toInt(),
            0x00000070.toInt() to 0x00400008.toInt(),
            0x0000006c.toInt() to 0x0ee47114.toInt(),
            0x0000a00c.toInt() to 0x00020400.toInt(),
            0x0000a010.toInt() to 0x00008068.toInt(),
            0x00001104.toInt() to 0x00000000.toInt(),
            0x0000a020.toInt() to 0x00000050.toInt(),
            0x0000a004.toInt() to 0x000b0500.toInt(),
            0x0000a008.toInt() to 0x00002404.toInt(),
            0x0000a000.toInt() to 0x000b0500.toInt(),
            0x0000b044.toInt() to 0x00000000.toInt(),
            0x0000b004.toInt() to 0x0000000a.toInt(),
            0x0000b040.toInt() to 0x0000000e.toInt(),
            0x0000b0c8.toInt() to 0x00000000.toInt(),
            0x0000b040.toInt() to 0x00000006.toInt(),
            0x0000b040.toInt() to 0x00000004.toInt(),
            0x00000000.toInt() to 0x4f006442.toInt(),
            0x00000000.toInt() to 0x0f006442.toInt(),
            0x000000b8.toInt() to 0x00000401.toInt(),
            0x000000b8.toInt() to 0x00000400.toInt(),
            0x0000b07c.toInt() to 0x00000000.toInt(),
            0x0000001c.toInt() to 0x00000001.toInt(),
            0x00400004.toInt() to 0x00000001.toInt(),
            0x00400004.toInt() to 0x00000000.toInt(),
            0x0000b000.toInt() to 0x00000158.toInt(),
            0x0000b044.toInt() to 0x00000000.toInt(),
            0x0000b004.toInt() to 0x0000000a.toInt(),
            0x0000b040.toInt() to 0x00000000.toInt(),
            0x0000b0c8.toInt() to 0x00000000.toInt(),
            0x0000b040.toInt() to 0x00000000.toInt(),
            0x0000b040.toInt() to 0x00000000.toInt(),
            0x00000000.toInt() to 0x4f006442.toInt(),
            0x00000000.toInt() to 0x0f006442.toInt(),
            0x000000b8.toInt() to 0x00000400.toInt(),
            0x000000b8.toInt() to 0x00000400.toInt(),
            0x0000b07c.toInt() to 0x00000000.toInt(),
            0x0000b074.toInt() to 0x00000002.toInt(),
            0x0000b078.toInt() to 0x000000a0.toInt(),
            0x000000c0.toInt() to 0x00000110.toInt(),
            0x000000c0.toInt() to 0x00000210.toInt(),
            0x0000b120.toInt() to 0x00000001.toInt(),
            0x0000e120.toInt() to 0x00000000.toInt(),
            0x0000b068.toInt() to 0x00000004.toInt(),
            0x0000b07c.toInt() to 0x00000001.toInt(),
            0x0000b07c.toInt() to 0x00000003.toInt(),
            0x000000b8.toInt() to 0x00000401.toInt(),
            0x000000b8.toInt() to 0x00000409.toInt(),
            0x00000000.toInt() to 0x4f006442.toInt(),
            0x00000000.toInt() to 0x4f00644a.toInt(),
            0x0000b080.toInt() to 0x00000077.toInt(),
            0x0000b084.toInt() to 0x0000000f.toInt(),
            0x0000b088.toInt() to 0x00000037.toInt(),
            0x0000b08c.toInt() to 0x00000037.toInt(),
            0x0000b090.toInt() to 0x000000df.toInt(),
            0x0000b094.toInt() to 0x00000057.toInt(),
            0x0000b098.toInt() to 0x00000037.toInt(),
            0x0000b09c.toInt() to 0x00000067.toInt(),
            0x0000b0a0.toInt() to 0x00000037.toInt(),
            0x0000b0a4.toInt() to 0x0000002f.toInt(),
            0x0000b0ac.toInt() to 0x00000028.toInt(),
            0x0000b0cc.toInt() to 0x00000001.toInt(),
            0x0000b000.toInt() to 0x000002f8.toInt(),
            0x0000b004.toInt() to 0x0000008a.toInt(),
            0x0000b01c.toInt() to 0x00000030.toInt(),
            0x0000b020.toInt() to 0x00002000.toInt(),
            0x0000b02c.toInt() to 0x000000ff.toInt(),
            0x0000b030.toInt() to 0x00003e80.toInt(),
            0x0000b028.toInt() to 0x00000fa0.toInt(),
            0x0000a000.toInt() to 0x000b0501.toInt(),
            0x0000a008.toInt() to 0x00002405.toInt(),
            0x0000a004.toInt() to 0x000b0501.toInt(),
            0x0000a020.toInt() to 0x00000150.toInt(),
            0x0000b040.toInt() to 0x00000007.toInt(),
            0x0000b064.toInt() to 0x00000006.toInt(),
            0x0000b040.toInt() to 0x0000000f.toInt(),
            0x0000b004.toInt() to 0x0000008a.toInt(),
            0x0000b0c8.toInt() to 0x00000003.toInt(),
            0x0000b044.toInt() to 0x00000001.toInt(),
            0x0000b000.toInt() to 0x000002f9.toInt(),
            0x00007008.toInt() to 0x00000001.toInt(),
            0x00007000.toInt() to 0x00070001.toInt(),
            0x00008000.toInt() to 0x0001e085.toInt(),
            0x00009008.toInt() to 0x00000644.toInt(),
            0x00000004.toInt() to 0xf0005042.toInt(),
            0x00000018.toInt() to 0x00000200.toInt(),
            0x00001014.toInt() to 0x11a1504d.toInt(),
            0x00009004.toInt() to 0x00000000.toInt(),
            0x00009000.toInt() to 0x00000200.toInt(),
            0x0000004c.toInt() to 0x00007641.toInt(),
            0x0000004c.toInt() to 0x00007643.toInt(),
            0x00000054.toInt() to 0x00000212.toInt(),
            0x0000005c.toInt() to 0x00200082.toInt(),
            0x0000005c.toInt() to 0x00200083.toInt(),
            0x0000004c.toInt() to 0x00007641.toInt(),
            0x00000074.toInt() to 0x00000003.toInt(),
            0x00000074.toInt() to 0x00000003.toInt(),
            0x0000000c.toInt() to 0x00000001.toInt(),
            0x0000000c.toInt() to 0x00000003.toInt(),
            0x0000000c.toInt() to 0x00000007.toInt(),
            // ── ERC（Event Rate Controller）──────────────────────────────
            //
            // 这几行是周期性黑屏的直接来源。2026-08-17 实测定案（会话
            // 20260817_140419，5.3 亿 token 全扫）：全画幅活跃期 61 MEv/s 超过下面
            // 写死的 50 MEv/s 目标，而三个 dropping control 全为 0 → ERC 无法抽样
            // 丢弃，只能整段节流，录进文件就是 26 段 82–90 ms 的时间轴真空（占
            // 35.4%）。1/4 ROI 的 22 MEv/s 未超标，零空洞。
            //
            // ⚠ 这不是 USB 带宽墙：瞬时吞吐实测到过 292 MB/s（2.34 Gbps），分布
            //   平滑无堆积；整条录制的平均 84.8 MB/s 其实低于可持续速率。
            //
            // 本序列是抓包逆向所得、唯一已知能把这台相机带起来的启动流程，因此
            // **保持原样不动**。运行期的 ERC/bias 覆盖走 SensorConfigController，
            // 由 UsbReader.onCameraInitialized 在 init 跑完之后重新下发（断流自愈
            // 会重跑整套 init，把 ESP 配置全部复位，所以必须挂在那个钩子上）。
            0x00006000.toInt() to 0x00155400.toInt(),
            // ⚠ 旧注释把这里标成「ERC ENABLE（0=关，1=开）」，与 OpenEB 寄存器表
            //   不符。0x6004 是 `erc/in_drop_rate_control`，bit0 = cfg_event_delay_fifo_en，
            //   不是使能位。真正的使能是下面的 0x6028 bit0，而这里写的 0x3 → bit0=1，
            //   **ERC 一直是开着的**。事件之所以没被丢弃，是 0x6050/0x6060/0x6070
            //   三个 dropping control 全为 0（见 phase5Activate）。
            //   RAW 内 OTHERS 的两路计数器逐条相等（in==out）已独立证实这一点。
            0x00006004.toInt() to 0x00000000.toInt(),   // erc/in_drop_rate_control
            0x00006008.toInt() to 0x000000c8.toInt(),   // erc/reference_period = 200 µs
            0x0000600c.toInt() to 0x00002710.toInt(),   // erc/td_target_event_rate = 10000 ×5000 = 50 MEv/s
            0x00006028.toInt() to 0x00000003.toInt(),   // erc/erc_enable, bit0=1 → 使能
            0x0000602c.toInt() to 0x00000001.toInt()
        )
        for ((a, v) in writes) sendDrain(regWrite(a, v))
    }

    private fun phase5Activate() {
        Log.d(INIT_TAG, "Phase 5: Activate")
        sendDrain(regWrite(0x00006050.toInt(), 0x00000000.toInt()))
        sendDrain(regWrite(0x00006060.toInt(), 0x00000000.toInt()))
        sendDrain(regWrite(0x00006070.toInt(), 0x00000000.toInt()))
        sendDrain(regWrite(0x00006000.toInt(), 0x00155401.toInt()))
        run { var ra = 0x00002000.toInt(); while (ra <= 0x0000209c.toInt()) { sendDrain(regWrite(ra, 0)); ra += 4 } }
        run { var ra = 0x00004000.toInt(); while (ra <= 0x00004054.toInt()) { sendDrain(regWrite(ra, 0)); ra += 4 } }
        sendDrain(regWrite(0x00004058.toInt(), 0x00ff0000.toInt()))
        sendDrain(regWrite(0x00007004.toInt(), 0x0000c1ff.toInt()))
        sendDrain(regWrite(0x00009008.toInt(), 0x00000644.toInt()))
        sendDrain(regWrite(0x00001014.toInt(), 0x11a1004d.toInt()))
        sendDrain(regWrite(0x00001018.toInt(), 0x11a10039.toInt()))
        sendDrain(regWrite(0x00001010.toInt(), 0x11a10066.toInt()))
        sendDrain(regWrite(0x00001004.toInt(), 0x11a10056.toInt()))
        sendDrain(regWrite(0x0000100c.toInt(), 0x11a10000.toInt()))
        sendDrain(regWrite(0x00001020.toInt(), 0x11a10014.toInt()))
        sendDrain(regWrite(0x0000b000.toInt(), 0x000002f9.toInt()))
        sendDrain(regWrite(0x00009028.toInt(), 0x00000000.toInt()))
        sendDrain(regWrite(0x00009008.toInt(), 0x00000645.toInt()))
        sendDrain(regWrite(0x0000002c.toInt(), 0x0022c724.toInt()))
        sendDrain(regWrite(0x00000004.toInt(), 0xf0005442.toInt()))
    }

    private fun regRead(addr: Int): ByteArray {
        val b = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN)
        b.put(byteArrayOf(0x02, 0x01, 0x01, 0x00))
        b.putInt(12); b.putInt(0); b.putInt(addr); b.putInt(1)
        return b.array()
    }

    private fun regWrite(addr: Int, value: Int): ByteArray {
        val b = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN)
        b.put(byteArrayOf(0x02, 0x01, 0x01, 0x40))
        b.putInt(12); b.putInt(0); b.putInt(addr); b.putInt(value)
        return b.array()
    }

    private fun sendDrain(cmd: ByteArray) {
        conn.bulkTransfer(cmdOut, cmd, cmd.size, 500)
        conn.bulkTransfer(cmdIn, rxBuf, rxBuf.size, 150)
    }
}