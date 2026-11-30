"""
Complete Automated Build Script for FRAME Tablet Edition APK.
Compiles resources with aapt2, compiles Java with javac, converts to classes.dex with D8,
bundles all offline web assets, and signs with uber-apk-signer.
Output: c:/Ngoding/xau_deep_sniper/FRAME_Tablet_Edition.apk
"""

import os
import sys
import shutil
import zipfile
import pathlib
import subprocess
import time

project_root = pathlib.Path(r"c:\Ngoding\xau_deep_sniper")
tools_dir = project_root / ".tools"
jdk_dir = tools_dir / "jdk17"
android_tools = tools_dir / "android"

java_exe = jdk_dir / "bin" / "java.exe"
javac_exe = jdk_dir / "bin" / "javac.exe"
aapt2_exe = android_tools / "aapt2.exe"
android_jar = android_tools / "android.jar"
r8_jar = android_tools / "r8.jar"
signer_jar = android_tools / "uber-apk-signer.jar"

src_android = project_root / "src" / "frame_tablet" / "android"
src_www = project_root / "src" / "frame_tablet" / "www"
build_dir = project_root / "build_tablet"
dist_dir = project_root / "dist_tablet"
final_apk_path = project_root / "FRAME_Tablet_Edition.apk"

def run_cmd(cmd_list, desc):
    print(f"[BUILD] {desc}...")
    t0 = time.time()
    res = subprocess.run(cmd_list, capture_output=True, text=True)
    print(f"STDOUT: {res.stdout}")
    if res.stderr:
        print(f"STDERR: {res.stderr}")
    if res.returncode != 0:
        print(f"ERROR in {desc} (code {res.returncode})")
        sys.exit(1)
    print(f"[BUILD] {desc} done in {time.time() - t0:.2f}s")
    return res.stdout

def build_apk():
    print("=======================================================")
    print("  BUILDING FRAME TABLET EDITION STANDALONE APK")
    print("=======================================================")

    # Clean previous build directories
    if build_dir.exists():
        shutil.rmtree(build_dir)
    if dist_dir.exists():
        shutil.rmtree(dist_dir)

    build_dir.mkdir(parents=True, exist_ok=True)
    dist_dir.mkdir(parents=True, exist_ok=True)
    classes_dir = build_dir / "classes"
    classes_dir.mkdir(parents=True, exist_ok=True)

    # 1. Compile resources with aapt2
    compiled_res = build_dir / "compiled_res.zip"
    run_cmd([
        str(aapt2_exe), "compile",
        "--dir", str(src_android / "res"),
        "-o", str(compiled_res)
    ], "Compiling Android resources (aapt2 compile)")

    # 2. Link resources and bundle web assets with aapt2
    unaligned_apk = build_dir / "unaligned_base.apk"
    manifest_xml = src_android / "AndroidManifest.xml"
    run_cmd([
        str(aapt2_exe), "link",
        "-I", str(android_jar),
        "--manifest", str(manifest_xml),
        "--min-sdk-version", "24",
        "--target-sdk-version", "34",
        "--version-code", "2",
        "--version-name", "1.1.0",
        "-o", str(unaligned_apk),
        "-A", str(src_www),
        str(compiled_res),
        "--auto-add-overlay"
    ], "Linking APK package & bundling web assets (aapt2 link)")

    # 3. Compile Java source with javac
    java_src = src_android / "src" / "com" / "flowdev" / "frame" / "tablet" / "MainActivity.java"
    run_cmd([
        str(javac_exe),
        "-cp", str(android_jar),
        "-d", str(classes_dir),
        str(java_src)
    ], "Compiling Java sources (javac)")

    # 4. Convert bytecode to Dalvik classes.dex with D8 (Release mode)
    class_files = [str(p) for p in classes_dir.rglob("*.class")]
    run_cmd([
        str(java_exe),
        "-cp", str(r8_jar),
        "com.android.tools.r8.D8",
        "--lib", str(android_jar),
        "--min-api", "24",
        "--release",
        "--output", str(build_dir)
    ] + class_files, f"Generating classes.dex from {len(class_files)} classes (D8 release)")

    # 5. Insert classes.dex into unaligned_base.apk
    print("[BUILD] Inserting classes.dex into APK...")
    dex_path = build_dir / "classes.dex"
    if not dex_path.exists():
        raise FileNotFoundError(f"Missing {dex_path}")

    # Open unaligned_base.apk and add classes.dex
    with zipfile.ZipFile(unaligned_apk, "a", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(dex_path, arcname="classes.dex")
    print(f"[BUILD] classes.dex added ({dex_path.stat().st_size} bytes)")

    # 6. Align and Sign APK with uber-apk-signer (Release Keystore)
    release_ks = android_tools / "release.keystore"
    signer_args = [
        str(java_exe),
        "-jar", str(signer_jar),
        "-a", str(unaligned_apk),
        "-o", str(dist_dir)
    ]
    if release_ks.exists():
        signer_args.extend([
            "--ks", str(release_ks),
            "--ksAlias", "frame_release",
            "--ksPass", "flowdev2026",
            "--ksKeyPass", "flowdev2026"
        ])
    run_cmd(signer_args, "Signing and ZipAligning APK with Release Keystore (v1/v2/v3)")

    # Find the signed apk in dist_dir (e.g. *-aligned-signed.apk)
    time.sleep(0.5)
    signed_apks = [p for p in dist_dir.glob("*.apk") if "aligned" in p.name or "signed" in p.name.lower()]
    if not signed_apks:
        signed_apks = list(dist_dir.glob("*.apk"))
    if not signed_apks:
        raise FileNotFoundError(f"No signed APK found in {dist_dir}")

    signed_apk = signed_apks[0]
    shutil.copy2(signed_apk, final_apk_path)

    apk_size_mb = final_apk_path.stat().st_size / (1024 * 1024)
    print("=======================================================")
    print(f"  BUILD SUCCESSFUL!")
    print(f"  Target APK: {final_apk_path}")
    print(f"  File Size:  {apk_size_mb:.2f} MB")
    print("=======================================================")

if __name__ == "__main__":
    build_apk()
