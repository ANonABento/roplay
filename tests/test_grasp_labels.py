"""The proposer's label generator (offline): scenes carry the eyes' spread and a view (unseen space), and the label
search leaves the runtime's stage-1 constants as they were."""
from roplay.learn import grasp_labels as GL


def test_gen_scene_has_spread_and_view():
    for table in ("demo_table", "cube_right"):
        meas, joints, asked = GL.gen_scene(table, 3)
        assert meas.views, table  # unseen space needs a view
        assert all(it.pose_std and 0.006 <= it.pose_std[0] <= 0.018 for it in meas.items)
        assert 1 <= len(asked) <= 3 and joints
        assert GL.gen_scene(table, 3)[0] == meas  # deterministic per (table, seed)


def test_label_search_is_a_subclass_and_runtime_untouched():
    from roplay.motion import grasp_search as gs

    LS = GL._label_search_cls()
    assert issubclass(LS, gs.GraspSearch)
    assert gs.BIN_TARGET == 48  # (the label run lifts it only inside one propose call and puts it back)
    assert GL.STAGES[0] == "kept"
