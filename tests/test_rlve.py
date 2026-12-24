import json
from collections import Counter
from types import SimpleNamespace

from lookup_reward import lookup_bonus
from sql_curriculum import Curriculum, ENVIRONMENTS


def test_bird_lookup_targets():
    from lookup_reward import bird_lookup_targets
    sql = ("SELECT * FROM nation n JOIN region r ON n.rid=r.id "
           "WHERE r.name='MIDDLE EAST' AND n.name='Egypt' AND flag='unknown' AND n.id='12'")
    assert bird_lookup_targets(sql, "Egypt in the Middle East") == [("region", "name", "MIDDLE EAST")]
    assert not bird_lookup_targets("SELECT * FROM t WHERE x='A' OR y='B'", "Question")


def test_lookup_evidence():
    info = {"lookup_targets": json.dumps([["nation", "name", "GERMANY"]])}
    final = "SELECT COUNT(*) FROM nation n WHERE n.name='GERMANY'"
    action = dict(name="run_sql", arguments=dict(sql="SELECT DISTINCT name FROM nation"))
    turns = [dict(action=action, feedback_added=True, feedback=dict(success=True, rows=[["GERMANY"]]))]
    score = dict(reward=1, sql_status="ok")
    assert lookup_bonus(info, turns, final, score) == 1.0
    assert lookup_bonus(info, turns, final.replace("GERMANY", "Germany"), score) == 0.2
    assert lookup_bonus(info, turns, final.replace("nation", "other"), score) == 0.2
    score["reward"] = 0
    assert lookup_bonus(info, turns, final, score) == 1.0
    action["arguments"]["sql"] = "SELECT 'GERMANY' AS name FROM nation"
    assert not lookup_bonus(info, turns, final, score)


def test_sampling_caps_and_resume():
    rows = [dict(extra_info=dict(env="bird", level=0, db_id="x")) for _ in range(80)]
    rows += [dict(extra_info=dict(env=e, level=l, db_id="x", template=e+str(l)))
             for e in ENVIRONMENTS for l in range(5)]
    loader = SimpleNamespace(dataset=rows, collate_fn=list)
    c = Curriculum(rows, 42, 8)
    batches = c.batches(loader, 8)
    first = next(batches)
    assert c.reserve([], "one", True) == "process_cap"
    pending = [(None, False)]*90
    for _ in range(5):
        assert c.reserve(pending,"one",True) is None
    assert c.reserve(pending,"one",False) == "template_cap"
    c.history = pending
    restored = Curriculum(rows, 42, 8)
    restored.restore(json.loads(json.dumps(c.state())))
    pending = []
    for _ in range(5):
        assert restored.reserve(pending,"two",True) is None
    assert restored.reserve(pending,"three",True) == "process_cap"
    rest = list(batches)
    assert list(restored.batches(loader,8)) == rest
    counts = Counter(r["extra_info"]["env"] for batch in [first]+rest for r in batch)
    assert counts == dict(bird=48, lookup=12, relations=8, counting=8, result=4)
    c.observe([rows[80]["extra_info"]]*128,[1]*128)
    assert c.level["lookup"]==1 and c.level["relations"]==0


def test_equivalent_lookup_filters():
    from lookup_reward import verified_lookup

    targets = [("nation", "name", "GERMANY")]
    turns = [dict(action=dict(name="run_sql", arguments=dict(sql="SELECT name FROM nation")),
                  feedback_added=True, feedback=dict(success=True, rows=[["GERMANY"]]))]
    prefix = "SELECT COUNT(*) FROM nation WHERE "
    for predicate in ("LOWER(name)=LOWER('Germany')", "name IN ('GERMANY')",
                      "name LIKE 'Germany'", "name COLLATE NOCASE='Germany'"):
        assert verified_lookup(turns, prefix+predicate, targets)
    for predicate in ("name LIKE 'Ger%'", "name IN ('GERMANY','FRANCE')", "name='Germany'"):
        assert not verified_lookup(turns, prefix+predicate, targets)
    assert verified_lookup(turns, "WITH n AS (SELECT name FROM nation) "
                           "SELECT count(*) FROM n WHERE name='GERMANY'", targets)
    assert not verified_lookup(turns, "WITH n AS (SELECT name FROM nation) "
                               "SELECT count(*) FROM other WHERE name='GERMANY'", targets)


def test_contrast_rejects_same_result():
    from dapo_data import contrast_sql, quality

    info = dict(env="relations", level=3)
    sql = "SELECT a.id FROM a JOIN b ON a.id=b.id AND a.k=b.k WHERE a.id=3"
    assert len(set(contrast_sql(info, sql))) == 2
    gold = dict(rows=[(3,)], columns=["id"], status="ok")
    assert quality(info, sql, gold, lambda _: gold) == "indistinguishable"
    assert quality(info, sql, gold, lambda _: {"status":"timeout"}) == "contrast_failed"


def test_exploration_not_counted():
    from sql_curriculum import LEVEL_WEIGHTS

    assert all(sum(w) == 100 for w in LEVEL_WEIGHTS)
    assert all(w[level+1] == 15 for level,w in enumerate(LEVEL_WEIGHTS[:-1]))
    rows = [dict(extra_info=dict(env="bird",level=0,db_id="x"))]
    rows += [dict(extra_info=dict(env=e,level=l,db_id="x",template=e+str(l)))
             for e in ENVIRONMENTS for l in range(5)]
    c = Curriculum(rows, 42, 8)
    assert not c.observe([rows[2]["extra_info"]]*128, [1]*128)
    assert c.level["lookup"] == 0 and not c.scores["lookup"] and not c.window["lookup"]

    c.level["lookup"] = 1
    for decision in ["stay", "downgrade"]:
        assert c.observe([rows[2]["extra_info"]]*128, [0]*128)[0]["decision"] == decision
    assert c.level["lookup"] == 0


def test_process_advantage():
    import torch
    from verl_dapo import combine_advantages, select_effective_groups
    mask = torch.tensor([[1,0],[1,1],[1,0],[1,1]])
    adv = torch.zeros_like(mask, dtype=torch.float)
    lookup = [1.,0.,0.2,0.]
    out, stats = combine_advantages(adv, mask, lookup, 2)
    assert torch.allclose(out[:,0],torch.tensor([.075,-.075,.015,-.015]))
    assert out[0,1]==0 and stats["sql/process_groups"]==2
    assert select_effective_groups("aabb",zip([1,1,0,0],lookup),2)==[[0,1],[2,3]]
    c = Curriculum.__new__(Curriculum)
    c.history = [(None,None)]*99
    pending = []
    for kind, cap in [("correct",5),("wrong",10)]:
        for _ in range(cap):
            assert c.reserve(pending,None,kind) is None
        assert c.reserve(pending,None,kind) == "process_cap"
