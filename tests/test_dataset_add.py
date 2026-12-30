import json

from training.dataset_add import public_session


def test_public_session_has_no_local_paths_ids_or_code():
    session = {
        "source_revision": "abc",
        "options": {
            "profile": "/home/me/profiles/jetson",
            "serial": "/dev/serial/by-id/x_42",
            "gamepad": "pad_42",
        },
        "files": {
            "source/main.cpp": {"sha256": "1", "content": "int main() {}"},
            "profile/profile.yaml": {"sha256": "2", "content": 'arm: {serial: "42", ir_index: 2}'},
            "profile/control_config.yaml": {"sha256": "3", "content": "rates: 100"},
        },
    }
    assert public_session(session) == {
        "source_revision": "abc",
        "options": {"profile": "jetson"},
        "files": {
            "source/main.cpp": {"sha256": "1"},
            "profile/profile.yaml": {"content": "arm: {ir_index: 2}"},
            "profile/control_config.yaml": {"sha256": "3", "content": "rates: 100"},
        },
    }
    assert "42" in json.dumps(session)  # the input is left alone
