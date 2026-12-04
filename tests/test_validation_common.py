from src.validation.common import git_info


def test_git_info_returns_commit_and_dirty_flag():
    info = git_info()
    assert set(info) == {"git_commit", "git_dirty"}
    assert info["git_dirty"] in (True, False, None)