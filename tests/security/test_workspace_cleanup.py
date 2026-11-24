from phasetrace.config import ROOT
def test_workspace_directory_is_release_clean():
    root=ROOT/'data'/'workspaces'; assert not any(p for p in root.iterdir() if p.name!='.gitkeep')
