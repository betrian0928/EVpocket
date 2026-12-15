// Top-level build file where you can add configuration options common to all sub-projects/modules.
plugins {
    alias(libs.plugins.android.application) apply false
    // :core is a plain Kotlin/JVM library; its plugin version must match the Kotlin Gradle plugin that AGP's
    // built-in Kotlin already puts on the build classpath (2.2.10 for AGP 9.2.1, `gradlew buildEnvironment`).
    alias(libs.plugins.kotlin.jvm) apply false
}