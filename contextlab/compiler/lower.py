"""Lowering: Instructions (Chapter 6's source of truth) to the IR, losslessly.

The rule names, skill annotations and example metadata become node fields, so the
passes read the same facts the hand-written checks in Chapters 6 and 7 read.
"""
from __future__ import annotations

from .ir import Node, Program


def lower_instructions(ins) -> Program:
    nodes = [Node("base", "base", 0, ins.base, source=f"instructions {ins.version}")]
    nodes += [Node(f"rule:{r}", "rule", 0, ins.rule_text[r], source=f"instructions {ins.version}",
                   attrs=(("name", r),)) for r in ins.rules]
    nodes += [Node(f"skill:{s.name}", "skill", 1, s.text, topics=tuple(s.topics), negates=tuple(s.negates),
                   prefers=s.prefers, source=f"instructions {ins.version}", attrs=(("name", s.name),))
              for s in ins.skills]
    nodes += [Node(f"example:{e.example_id}", "example", 1, e.text, topics=(e.topic,),
                   source=f"reviewed {e.source}",
                   attrs=tuple(sorted({"id": e.example_id, "det": e.source, "state": e.state,
                                       "loss": e.loss, "cites": e.cites}.items())))
              for e in ins.examples]
    return Program(ins.version, tuple(nodes), passes=("lower",))
