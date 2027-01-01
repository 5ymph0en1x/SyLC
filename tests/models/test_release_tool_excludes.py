"""The publication tool must never carry local or secret files into the GitHub tree.

`quest_app_native` is copied as a whole tree, and a developer's checkout of it
holds the APK signing key, the Android SDK path of that machine and the IDE's
own state. `app/build.gradle.kts` says the key is not distributed; the tool has
to agree with it.
"""
import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _tool():
    path = os.path.join(ROOT, "tools_dev", "make_github_release.py")
    spec = importlib.util.spec_from_file_location("make_github_release", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("relative", [
    "quest_app_native/sylc-release.keystore",
    "quest_app_native\\sylc-release.keystore",
    "quest_app_native/app/debug.jks",
    "quest_app_native/local.properties",
    "quest_app_native/keystore.properties",
    "quest_app_native/sylc-release-v2.keystore",
    "quest_app_native/sylc-release.lineage",
    "quest_app_native/mdp.txt",
    "quest_app_native/.kotlin/sessions/kotlin-compiler.salive",
    "quest_app_native/.idea/workspace.xml",
    "quest_app_native/.idea/caches/deviceStreaming.xml",
])
def test_local_and_secret_files_are_left_out(relative):
    assert _tool()._excluded(relative)


def test_leap_build_products_stay_local():
    tool = _tool()
    root = "mvc_realtime_demuxer/shutter/leap/firmware/"
    assert tool._excluded(root + "build/emetteur.elf")
    assert not tool._excluded(root + "compile.sh")
    assert not tool._excluded(root + "emetteur.c")


@pytest.mark.parametrize("relative", [
    "quest_app_native/app/build.gradle.kts",
    "quest_app_native/gradle.properties",
    "quest_app_native/gradle/wrapper/gradle-wrapper.properties",
    "quest_app_native/settings.gradle.kts",
])
def test_the_gradle_project_itself_is_still_published(relative):
    assert not _tool()._excluded(relative)


@pytest.mark.parametrize("name", ["emitter.img", "leap_slot0-libre.img"])
def test_only_reviewed_leap_images_are_published(tmp_path, name):
    tool = _tool()
    original = os.path.join(ROOT, "mvc_realtime_demuxer", "shutter", "leap", name)
    assert not tool._is_leap_program(original)
    with open(original, "rb") as f:
        image = f.read()
    for token, data in [(name, image[:-1]), (name, b"wrong"), ("personal.bin", image)]:
        copy = tmp_path / token
        copy.write_bytes(data)
        assert tool._is_leap_program(copy)


def test_the_idea_folder_is_not_even_walked():
    # The tree walk prunes directories by testing "<dir>/x".
    assert _tool()._excluded("quest_app_native/.idea/x")


def test_the_published_gradle_script_holds_no_signing_password():
    """The passwords come from keystore.properties or the environment."""
    script = open(os.path.join(ROOT, "quest_app_native", "app", "build.gradle.kts"),
                  encoding="utf-8").read()
    for line in script.splitlines():
        stripped = line.strip()
        if stripped.startswith(("storePassword", "keyPassword")):
            assert '"' not in stripped.split("=", 1)[1], stripped
    assert 'File(signingDir, "keystore.properties")' in script


def test_git_ignores_the_signing_material():
    ignore = open(os.path.join(ROOT, ".gitignore"), encoding="utf-8").read().splitlines()
    for rule in ("*.keystore", "*.jks", "*.lineage", "keystore.properties", "local.properties",
                 "mdp.txt"):
        assert rule in ignore, rule


def test_a_file_that_quotes_a_signing_password_is_refused_whatever_its_name(tmp_path, monkeypatch):
    """The exclusion list names files; this one looks at what they hold."""
    tool = _tool()
    monkeypatch.setattr(tool, "_SIGNING_SECRETS", [b"not-a-real-password-42"])
    note = tmp_path / "a name nobody thought of.txt"
    note.write_bytes(b"reminder: not-a-real-password-42\r\n")
    harmless = tmp_path / "build.gradle.kts"
    harmless.write_bytes(b'storePassword = props["storePassword"]\r\n')
    assert tool._holds_signing_secret(str(note))
    assert not tool._holds_signing_secret(str(harmless))


def test_nothing_the_tool_would_publish_holds_a_signing_password():
    """Run on the real tree, with the real keystore.properties when there is one."""
    tool = _tool()
    if not tool._signing_secrets():
        pytest.skip("no quest_app_native/keystore.properties on this machine")
    holders = []
    for tree in tool.TREES:
        base = os.path.join(ROOT, tree)
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if not tool._excluded(
                os.path.relpath(os.path.join(dirpath, d), ROOT) + "/x")]
            for filename in filenames:
                path = os.path.join(dirpath, filename)
                relative = os.path.relpath(path, ROOT)
                if not tool._excluded(relative) and tool._holds_signing_secret(path):
                    holders.append(relative)
    for name in tool.ROOT_FILES + tool.EXTRA_FILES:
        path = os.path.join(ROOT, name)
        if os.path.isfile(path) and tool._holds_signing_secret(path):
            holders.append(name)
    assert holders == []


def test_the_maintainers_working_notes_are_never_published():
    """RELEASE_NOTES.md and REFACTORING_PLAN.md stay in the source checkout.

    Listing them made the tool copy them into the publication tree, and made a
    dry run from a published checkout (which has never carried them) fail.
    """
    tool = _tool()
    selected = (list(tool.ROOT_FILES) + list(tool.RUNTIME_FILES)
                + list(tool.EXTRA_FILES))
    for name in tool.INTERNAL_DOCS:
        assert name not in selected, name
    assert set(tool.INTERNAL_DOCS) == {"RELEASE_NOTES.md", "REFACTORING_PLAN.md"}


def test_published_docs_do_not_point_at_unpublished_ones():
    for doc in ("README.md", "BUILD.md"):
        text = open(os.path.join(ROOT, doc), encoding="utf-8").read()
        for name in _tool().INTERNAL_DOCS:
            assert name not in text, (doc, name)


def test_a_dry_run_from_a_published_checkout_finds_every_listed_file(tmp_path):
    """Run the tool as it sits in a published tree: nothing may be MISSING."""
    import shutil
    import subprocess
    import sys
    tool = _tool()
    published = tmp_path / "published"
    names = (list(tool.ROOT_FILES) + list(tool.RUNTIME_FILES)
             + list(tool.EXTRA_FILES))
    for name in names:
        src = os.path.join(ROOT, name)
        if not os.path.isfile(src):
            continue  # the source check below reports these
        dst = published / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Size does not matter to a dry run: an empty stand-in is enough.
        dst.write_bytes(b"" if os.path.getsize(src) > 1_000_000 else open(src, "rb").read())
    for tree in tool.TREES:
        (published / tree).mkdir(parents=True, exist_ok=True)
    shutil.copy2(os.path.join(ROOT, "tools_dev", "make_github_release.py"),
                 published / "tools_dev" / "make_github_release.py")
    run = subprocess.run(
        [sys.executable, str(published / "tools_dev" / "make_github_release.py"),
         "--dry-run", "--dest", str(tmp_path / "out")],
        capture_output=True, text=True, cwd=str(published))
    assert "MISSING" not in run.stdout, run.stdout
    for name in names:
        assert os.path.isfile(os.path.join(ROOT, name)), name


def test_the_key_rotation_script_is_published_and_asks_for_the_password():
    """The procedure is public; the key, its successor and the passwords are not."""
    tool = _tool()
    relative = "scripts/build/rotate_quest_signing_key.ps1"
    assert not tool._excluded(relative)
    script = open(os.path.join(ROOT, *relative.split("/")), encoding="utf-8").read()
    assert "Read-Host -AsSecureString" in script
    # A PKCS12 password outside ASCII signs with keytool and fails in Gradle.
    assert "Test-PasswordIsPortable" in script


def test_the_release_build_is_resigned_with_the_lineage_when_a_rotation_exists():
    script = open(os.path.join(ROOT, "quest_app_native", "app", "build.gradle.kts"),
                  encoding="utf-8").read()
    assert "toTransformMany(SingleArtifact.APK)" in script
    assert '"--next-signer"' in script and '"--lineage"' in script
    # Passwords reach apksigner through the environment, not the command line.
    assert '"env:SYLC_SIGN_NEXT_STORE"' in script
    # A rotation declared but incomplete must stop the build, not fall back.
    assert "rotationDeclared && !canRotateRelease" in script
