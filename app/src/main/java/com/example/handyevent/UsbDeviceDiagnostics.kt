package com.example.handyevent

import android.hardware.usb.UsbConstants
import android.hardware.usb.UsbDevice
import android.os.Build

/** Descriptor-only diagnostics: no USB open, transfer, or reader-buffer allocation. */
fun describeUsbDevice(device: UsbDevice): String {
    val sb = StringBuilder()
    sb.appendLine("Device: ${device.productName}")
    sb.appendLine("VID/PID: 0x${device.vendorId.toString(16).uppercase()} / 0x${device.productId.toString(16).uppercase()}")

    // UsbDevice.version is bcdDevice (device release), not bcdUSB or negotiated link speed.
    val release = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) device.version else "unknown"
    sb.appendLine("Device release: $release")
    sb.appendLine("Negotiated USB rate: not measured")
    sb.appendLine("Interfaces  : ${device.interfaceCount}")
    sb.appendLine()

    for (i in 0 until device.interfaceCount) {
        val iface = device.getInterface(i)
        sb.appendLine("Interface $i — class=${iface.interfaceClass} subclass=${iface.interfaceSubclass} proto=${iface.interfaceProtocol}")
        for (j in 0 until iface.endpointCount) {
            val ep = iface.getEndpoint(j)
            val dir = if (ep.direction == UsbConstants.USB_DIR_IN) "IN" else "OUT"
            val type = when (ep.type) {
                UsbConstants.USB_ENDPOINT_XFER_BULK -> "BULK"
                UsbConstants.USB_ENDPOINT_XFER_INT  -> "INT"
                UsbConstants.USB_ENDPOINT_XFER_ISOC -> "ISOC"
                UsbConstants.USB_ENDPOINT_XFER_CONTROL -> "CTRL"
                else -> "?"
            }
            val marker = if (ep.direction == UsbConstants.USB_DIR_IN && ep.type == UsbConstants.USB_ENDPOINT_XFER_BULK) " ◀ bulk IN" else ""
            sb.appendLine("  EP$j: addr=0x${ep.address.toString(16)} $dir $type maxPkt=${ep.maxPacketSize}$marker")
        }
        sb.appendLine()
    }
    return sb.toString()
}
