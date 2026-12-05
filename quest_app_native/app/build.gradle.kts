import com.android.build.api.artifact.ArtifactTransformationRequest
import com.android.build.api.artifact.SingleArtifact
import com.android.build.api.variant.BuiltArtifact
import java.util.Properties
import javax.inject.Inject
import org.gradle.process.ExecOperations

plugins {
    id("com.android.application")
}

// Release signing is local to the author's machine and never published: the
// key (sylc-release.keystore), its successor if there is one, and their
// passwords (keystore.properties, or the SYLC_KEYSTORE_PASSWORD /
// SYLC_KEY_PASSWORD environment variables) sit beside this project, outside the
// repository - or in the folder named by -PsylcSigningDir=<path>. A checkout
// without them signs the release build with the debug key, so `assembleRelease`
// still builds.
val signingDir: File = providers.gradleProperty("sylcSigningDir").orNull?.let { File(it) }
    ?: rootProject.projectDir
val releaseKeystore = File(signingDir, "sylc-release.keystore")
val releaseSigning = Properties().apply {
    val file = File(signingDir, "keystore.properties")
    if (file.exists()) file.inputStream().use { load(it) }
}
val releaseStorePassword: String? = releaseSigning.getProperty("storePassword")
    ?: providers.environmentVariable("SYLC_KEYSTORE_PASSWORD").orNull
val releaseKeyPassword: String? = releaseSigning.getProperty("keyPassword")
    ?: providers.environmentVariable("SYLC_KEY_PASSWORD").orNull
    ?: releaseStorePassword
val releaseKeyAlias: String = releaseSigning.getProperty("keyAlias") ?: "sylc"
val canSignRelease = releaseKeystore.exists() && releaseStorePassword != null

// Key rotation (APK Signature Scheme v3). A self-signed key cannot be revoked;
// it can hand over to a successor. scripts/build/rotate_quest_signing_key.ps1
// creates the successor and the signed hand-over ("lineage") and records them
// as the rotated* entries of keystore.properties. From then on every release
// APK is signed by BOTH keys: a device that knows the first key installs it as
// an ordinary update, and after that update it accepts the successor only.
// The Android Gradle plugin signs with one key, so the release APK it produces
// is re-signed by RotateReleaseSigning below before it reaches build/outputs.
val rotatedKeystore: File? = releaseSigning.getProperty("rotatedStoreFile")?.let { File(signingDir, it) }
val rotatedLineage: File? = releaseSigning.getProperty("rotatedLineageFile")?.let { File(signingDir, it) }
val rotatedStorePassword: String? = releaseSigning.getProperty("rotatedStorePassword")
val rotatedKeyPassword: String? = releaseSigning.getProperty("rotatedKeyPassword") ?: rotatedStorePassword
val rotatedKeyAlias: String = releaseSigning.getProperty("rotatedKeyAlias") ?: releaseKeyAlias
// apksigner's own default (API 33) unless keystore.properties says otherwise:
// below that level a device keeps trusting the first key, which is how the
// platform's authors chose to sidestep rotation bugs in Android 9 to 12L.
val rotatedMinSdk: Int? = releaseSigning.getProperty("rotatedMinSdk")?.trim()?.toIntOrNull()
val rotationDeclared = rotatedKeystore != null || rotatedLineage != null
val canRotateRelease = canSignRelease && rotatedStorePassword != null &&
    rotatedKeystore?.exists() == true && rotatedLineage?.exists() == true
if (rotationDeclared && !canRotateRelease) {
    // An APK signed by the first key alone would be refused by every device
    // that already took the rotated one: better no build than that build.
    throw GradleException(
        "keystore.properties in $signingDir declares a rotated signing key, but the first key, " +
            "the successor, the lineage or a password is missing. Restore them, or remove the " +
            "rotated* entries if the rotation was never published.")
}

/** Re-signs the release APK with the first key, its successor and the lineage. */
abstract class RotateReleaseSigning @Inject constructor(
    private val execOperations: ExecOperations,
) : DefaultTask() {
    @get:InputFiles
    @get:PathSensitive(PathSensitivity.RELATIVE)
    abstract val signedApks: DirectoryProperty

    @get:OutputDirectory
    abstract val rotatedApks: DirectoryProperty

    @get:Internal
    abstract val request: Property<ArtifactTransformationRequest<RotateReleaseSigning>>

    @get:InputFile
    @get:PathSensitive(PathSensitivity.NONE)
    abstract val apksignerJar: RegularFileProperty

    @get:InputFile
    @get:PathSensitive(PathSensitivity.NONE)
    abstract val firstStore: RegularFileProperty

    @get:InputFile
    @get:PathSensitive(PathSensitivity.NONE)
    abstract val successorStore: RegularFileProperty

    @get:InputFile
    @get:PathSensitive(PathSensitivity.NONE)
    abstract val lineage: RegularFileProperty

    @get:Input
    abstract val firstAlias: Property<String>

    @get:Input
    abstract val successorAlias: Property<String>

    @get:Input
    @get:Optional
    abstract val rotationMinSdk: Property<Int>

    // Passwords travel in the child process's environment, never on its
    // command line, and are not part of the task's cache key.
    @get:Internal
    abstract val passwords: MapProperty<String, String>

    @TaskAction
    fun rotate() {
        request.get().submit(this) { artifact: BuiltArtifact ->
            val input = File(artifact.outputFile)
            val output = rotatedApks.get().file(input.name).asFile
            val arguments = mutableListOf(
                "sign",
                "--ks", firstStore.get().asFile.path, "--ks-key-alias", firstAlias.get(),
                "--ks-pass", "env:SYLC_SIGN_FIRST_STORE", "--key-pass", "env:SYLC_SIGN_FIRST_KEY",
                "--next-signer",
                "--ks", successorStore.get().asFile.path, "--ks-key-alias", successorAlias.get(),
                "--ks-pass", "env:SYLC_SIGN_NEXT_STORE", "--key-pass", "env:SYLC_SIGN_NEXT_KEY",
                "--lineage", lineage.get().asFile.path,
            )
            rotationMinSdk.orNull?.let { arguments += listOf("--rotation-min-sdk-version", it.toString()) }
            arguments += listOf("--out", output.path, input.path)
            execOperations.javaexec {
                classpath(apksignerJar.get().asFile)
                mainClass.set("com.android.apksigner.ApkSignerTool")
                environment(passwords.get())
                args(arguments)
            }
            output
        }
    }
}

android {
    namespace = "com.magma.sylc.quest"
    compileSdk {
        version = release(36) {
            minorApiLevel = 1
        }
    }

    defaultConfig {
        applicationId = "com.magma.sylc.quest"
        // 26 (Android 8.0), not 33: one APK for the Quest AND for phones.
        // minSdk is the ONE thing that actually blocks a phone install — the
        // package installer ignores <uses-feature>, and every Quest-only feature
        // here is already declared required="false". 26 is the true floor and it
        // is a resource constraint, not a dependency one: <adaptive-icon> needs
        // 26, while the Meta Spatial and androidx.xr AARs merge happily as low
        // as 24. Quest 3 runs Android 12+, so nothing about it changes.
        minSdk = 26
        // 34, not 36: Horizon OS accepts 32-36 for a 2D panel app but only
        // 32-34 for an immersive one, and QuestStereoActivity makes this an
        // immersive app. The store rejects the upload above 34. Nothing here
        // needs an API above 34; compileSdk stays at 36 so the newer AndroidX
        // artifacts still compile.
        targetSdk = 34
        // 6 / 1.3.1: same app as 1.3, first release signed by the rotated key.
        versionCode = 6
        versionName = "1.3.1"
    }

    signingConfigs {
        // Persistent self-signed release key (quest_app_native/sylc-release.keystore).
        // NOT the SDK debug key: Play Protect on Android 14+ hard-blocks
        // never-seen apps signed with the well-known debug certificate when
        // they arrive via messaging apps ("Appli bloquée pour protéger votre
        // appareil", and the install session dies even after "Installer quand
        // même"). A stable release identity + non-debuggable build restores
        // the normal sideload flow. The key asserts UPDATE CONTINUITY: whoever
        // holds it can publish an update Android accepts over the installed
        // app, so neither the key nor its passwords are in the repository.
        if (canSignRelease) {
            create("release") {
                storeFile = releaseKeystore
                storePassword = releaseStorePassword
                keyAlias = releaseKeyAlias
                keyPassword = releaseKeyPassword
            }
        }
    }

    buildTypes {
        release {
            // Horizon OS is arm64-only, so the armeabi-v7a / x86 / x86_64
            // slices the Meta Spatial, ARCore and androidx.xr AARs contribute
            // are pure download weight on every device that can run this app
            // (the store flags the 32-bit ones outright). Filtering on the
            // release build only keeps x86_64 available in debug, which is what
            // the Android XR emulator needs to load those same libraries.
            ndk {
                abiFilters += "arm64-v8a"
            }
            isMinifyEnabled = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            // The release keystore and its passwords are NOT distributed (see
            // the top of this file). Public checkouts fall back to the debug
            // key so `assembleRelease` still builds.
            signingConfig = if (canSignRelease)
                signingConfigs.getByName("release")
            else
                signingConfigs.getByName("debug")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    buildFeatures {
        viewBinding = true
    }
    testOptions {
        unitTests {
            // Protocol parsing logs through android.util.Log on its fallback
            // paths; without this the stub throws and hides the real assertion.
            isReturnDefaultValues = true
        }
    }
    packaging {
        jniLibs {
            keepDebugSymbols += setOf(
                "**/libAetherGlobals.so",
                "**/libMetaSpatialSDK*.so",
                "**/libopenxr_loader.so",
                "**/libthird-party_zlib_1_3_1_z.so",
                "**/libandroidx.xr.*.so",
                "**/libarcore_sdk_*.so",
                "**/libimpress_api_jni.so"
            )
        }
    }
}

androidComponents {
    onVariants(selector().withBuildType("release")) { variant ->
        if (!canRotateRelease) return@onVariants
        val buildTools = androidComponents.sdkComponents.sdkDirectory.map { sdk ->
            // The newest build-tools that carry apksigner; any of them can sign
            // with a lineage (the option dates from build-tools 30).
            sdk.dir("build-tools").asFile.listFiles().orEmpty()
                .filter { File(it, "lib/apksigner.jar").isFile }
                .maxWithOrNull(compareBy<File> { it.name.substringBefore('.').toIntOrNull() ?: 0 }
                    .thenBy { it.name })
                ?.let { File(it, "lib/apksigner.jar") }
                ?: throw GradleException("No Android build-tools with apksigner under ${sdk.asFile}")
        }
        val task = tasks.register<RotateReleaseSigning>(
            "rotate${variant.name.replaceFirstChar { it.uppercase() }}Signing") {
            apksignerJar.fileProvider(buildTools)
            firstStore.set(releaseKeystore)
            successorStore.set(rotatedKeystore!!)
            lineage.set(rotatedLineage!!)
            firstAlias.set(releaseKeyAlias)
            successorAlias.set(rotatedKeyAlias)
            rotatedMinSdk?.let { rotationMinSdk.set(it) }
            passwords.set(mapOf(
                "SYLC_SIGN_FIRST_STORE" to releaseStorePassword!!,
                "SYLC_SIGN_FIRST_KEY" to releaseKeyPassword!!,
                "SYLC_SIGN_NEXT_STORE" to rotatedStorePassword!!,
                "SYLC_SIGN_NEXT_KEY" to rotatedKeyPassword!!,
            ))
        }
        val transformation = variant.artifacts.use(task)
            .wiredWithDirectories(RotateReleaseSigning::signedApks, RotateReleaseSigning::rotatedApks)
            .toTransformMany(SingleArtifact.APK)
        task.configure { request.set(transformation) }
    }
}

dependencies {
    // Unit tests run on the JVM, where android.jar's org.json is a stub that
    // throws. The real implementation makes the protocol tests meaningful.
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20240303")

    implementation("androidx.core:core-ktx:1.18.0")
    implementation("androidx.appcompat:appcompat:1.7.1")
    implementation("com.google.android.material:material:1.14.0")
    implementation("androidx.constraintlayout:constraintlayout:2.2.1")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.11.0")

    // Android XR emulator: Home Space / Full Space transitions.
    implementation("androidx.xr.runtime:runtime:1.0.0-beta01")
    implementation("androidx.xr.scenecore:scenecore:1.0.0-beta01")

    // Native immersive rendering for Meta Quest / Horizon OS.
    implementation("com.meta.spatial:meta-spatial-sdk:0.13.2")
    implementation("com.meta.spatial:meta-spatial-sdk-toolkit:0.13.2")
    implementation("com.meta.spatial:meta-spatial-sdk-vr:0.13.2")
}
