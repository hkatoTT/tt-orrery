"""orrery/countjoin.py: the staged-join rule on hand-made runs (no library needed)."""

from orrery import countjoin


class FakeRun:
    """The three things analyze reads: trace_events (kind 1 = a wait), wake_word (per wait: addr, v_park, v_wake,
    effects) and noc_log."""

    def __init__(self, waits, words, atomics):
        self._w, self._ww, self._a = waits, words, atomics

    def trace_events(self):
        return self._w

    def wake_word(self):
        return self._ww

    def noc_log(self):
        return self._a


MIX, WORD, COORD = 7, 0x9000, 5 | (3 << 6)


def atom(src, t, t_done=None):
    a = {"kind": "atomic", "t_issue": t, "far_coord": COORD, "far_addr": WORD, "tile": src}
    if t_done is not None:
        a["t_done"] = t_done
    return a


def wait(t0, pc=0x100):
    return (t0, t0 + 10, MIX, 1, 4, 0, pc, 0)


def run_of(stages, slices=4, staged=True):
    """slices sources each raising WORD `stages` times; the mix core (NCRISC) waits at slices x (k + 1) after each
    stage (staged) or once at the end (a plain join); a push (a side effect) between its exits. Stage k's increments
    land in its wait (1000 + 50 k .. + 10), the next stage's after the core parks again."""
    atomics = [atom(100 + s, 1001 + 50 * k + s) for k in range(stages) for s in range(slices)]
    waits, words = [], []
    if staged:
        for k in range(stages):
            waits.append(wait(1000 + 50 * k))
            words.append((WORD, slices * (k + 1) - 1, slices * (k + 1), k))  # effects k: a push after each exit
    else:
        waits.append(wait(1000))
        words.append((WORD, slices * stages - 1, slices * stages, 0))
    return FakeRun(waits, words, atomics)


def test_staged_counter_is_found():
    f = countjoin.analyze(run_of(4), [(1, 0, 10_000)], lambda t: COORD)
    assert len(f) == 1
    x = f[0]
    assert x["tile"] == MIX and x["word"] == WORD and x["total"] == 16 and len(x["sources"]) == 4
    assert [e["threshold_at_most"] for e in x["staged_exits"]] == [4, 8, 12]  # (16 = the total: a join)
    assert x["kind"] == "staged" and x["unpaced"] == 4
    assert "4 sources" in countjoin.line(x)


def test_plain_join_is_not():
    assert countjoin.analyze(run_of(4, staged=False), [(1, 0, 10_000)], lambda t: COORD) == []


def test_one_increment_each_is_not():
    assert countjoin.analyze(run_of(1), [(1, 0, 10_000)], lambda t: COORD) == []


def test_reparks_are_not_exits():
    # the core woke at 1 and 2 of 4 without leaving its loop (no side effect), then went on at 4: one exit, at the total
    atomics = [atom(100 + s, 1000 + s) for s in range(4)]
    waits = [wait(1000), wait(1010), wait(1020)]
    words = [(WORD, 0, 1, 0), (WORD, 1, 2, 0), (WORD, 3, 4, 0)]
    assert countjoin.analyze(FakeRun(waits, words, atomics), [(1, 0, 10_000)], lambda t: COORD) == []


def test_single_source_is_not():
    atomics = [atom(100, 1000 + k) for k in range(4)]
    waits = [wait(1000 + 50 * k) for k in range(4)]
    words = [(WORD, k, k + 1, k) for k in range(4)]
    assert countjoin.analyze(FakeRun(waits, words, atomics), [(1, 0, 10_000)], lambda t: COORD) == []


def test_paced_sources_are_not():
    # the same staged counter, but each source waits for a credit from the mix core (a wake by a NoC effect of tile
    # MIX) before each increment after its first: flow control, no source can run ahead
    r = run_of(4)
    for s_ in range(4):
        for k in range(1, 4):
            t = 1000 + 50 * k + s_ - 1
            r._w.append((t - 5, t, 100 + s_, 1, 0, 0, 0x200, (3 << 28) | MIX))
            r._ww.append((0x8000, 0, 1, 0))
    assert countjoin.analyze(r, [(1, 0, 10_000)], lambda t: COORD) == []


def test_once_each_below_the_total():
    # 8 sources raise the word once each; the core takes the first 4 (exit at 4 of 8, a push after it), then all 8
    atomics = [atom(100 + s, 1000 + s) for s in range(4)] + [atom(104 + s, 1051 + s) for s in range(4)]
    waits, words = [wait(1000), wait(1050)], [(WORD, 3, 4, 0), (WORD, 7, 8, 1)]
    f = countjoin.analyze(FakeRun(waits, words, atomics), [(1, 0, 10_000)], lambda t: COORD)
    assert len(f) == 1 and f[0]["kind"] == "once" and [e["threshold_at_most"] for e in f[0]["staged_exits"]] == [4]


def test_last_increment_before_the_next_park_is_the_total():
    # an equality wait for all 8: the core woke at 7 (wait ends at 1010), ran its loop again, and the 8th landed (halfway
    # between its issue 1000 and its t_done 1040: 1020) before it parked elsewhere (1050, a push before): it went on at
    # the total, not at 7 (as an mHC mix core does)
    atomics = [atom(100 + s, 990 + s, 996 + s) for s in range(7)] + [atom(107, 1000, 1040)]
    waits, words = [wait(1000), wait(1050, pc=0x200)], [(WORD, 6, 7, 0), (0x8000, 0, 1, 1)]
    assert countjoin.analyze(FakeRun(waits, words, atomics), [(1, 0, 10_000)], lambda t: COORD) == []
    # the same, the 8th landing (1070) only after that park: the core went on at 7 of 8
    atomics[-1] = atom(107, 1060, 1080)
    f = countjoin.analyze(FakeRun(waits, words, atomics), [(1, 0, 10_000)], lambda t: COORD)
    assert len(f) == 1 and f[0]["kind"] == "once" and [e["threshold_at_most"] for e in f[0]["staged_exits"]] == [7]


def credit_run(raisers, wake_at=1080):
    """run_of(4) with each source parking once on a credit word 0xA000 of its own tile (wake at `wake_at`, woken by
    tile 200, not by MIX), the word raised by NoC atomics from `raisers` (once each)."""
    r = run_of(4)
    for s_ in range(4):
        r._w.append((wake_at - 20 + s_, wake_at + s_, 100 + s_, 1, 0, 0, 0x300, (3 << 28) | 200))
        r._ww.append((0xA000, 0, len(raisers), 0))
    r._a.extend({"kind": "atomic", "t_issue": wake_at - 30 + i, "far_coord": COORD, "far_addr": 0xA000, "tile": t}
                for i, t in enumerate(raisers))
    r._a.sort(key=lambda x: x["t_issue"])
    return r


def test_paced_through_a_counted_join():
    # each source's credit is a counter the mix core raises with another tile (a slot freed when both consumers released
    # it: the experts op's h-slot hand-off), parked on between its first and last increment:
    # listed as "paced" (for review), not "staged"
    f = countjoin.analyze(credit_run([MIX, 200]), [(1, 0, 10_000)], lambda t: COORD)
    assert len(f) == 1 and f[0]["kind"] == "paced" and f[0]["unpaced"] == 0 and f[0]["paced_by_credit"] == 4
    assert [e["threshold_at_most"] for e in f[0]["staged_exits"]] == [4, 8, 12]
    assert "4 paced through another counted join" in countjoin.line(f[0])


def test_credit_the_core_does_not_raise_is_staged():
    # the credit word raised by other tiles only: no loop back to the mix core, still staged
    f = countjoin.analyze(credit_run([200, 201]), [(1, 0, 10_000)], lambda t: COORD)
    assert len(f) == 1 and f[0]["kind"] == "staged" and f[0]["unpaced"] == 4 and f[0]["paced_by_credit"] == 0


def test_credit_after_the_last_increment_is_staged():
    # the sources park on the core's counter only after their last increment of the word (a hand-back at the end, as the
    # PART_RT counter form's P): it paces nothing, still staged
    f = countjoin.analyze(credit_run([MIX, 200], wake_at=1300), [(1, 0, 10_000)], lambda t: COORD)
    assert len(f) == 1 and f[0]["kind"] == "staged" and f[0]["unpaced"] == 4


def test_paced_through_a_sibling_consumer():
    # the credit word raised by tile 300 (not MIX) and tile 200; tile 300 is a sibling consumer: it parks on a word of
    # its own (0xB000, coord 300) raised by all 4 sources -> "paced"; without that park, staged
    coords = {300: 9 | (3 << 6)}
    co = lambda t: coords.get(t, COORD)  # noqa: E731
    r = credit_run([300, 200])
    r._a.extend({"kind": "atomic", "t_issue": 900 + s_, "far_coord": coords[300], "far_addr": 0xB000, "tile": 100 + s_}
                for s_ in range(4))
    r._a.sort(key=lambda x: x["t_issue"])
    assert countjoin.analyze(r, [(1, 0, 10_000)], co)[0]["kind"] == "staged"
    r._w.append((905, 910, 300, 1, 0, 0, 0x400, 0))
    r._ww.append((0xB000, 3, 4, 0))
    f = countjoin.analyze(r, [(1, 0, 10_000)], co)
    assert len(f) == 1 and f[0]["kind"] == "paced" and f[0]["paced_by_credit"] == 4
