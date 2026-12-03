"""Long-Output Context Engineering: Persistent Artifact State, Revision Manifests, and Editorial Verification.

Supports generating and incrementally revising substantial technical, financial, or
regulatory documents across multiple sessions while preserving:
- Hierarchical outline & section dependency DAG.
- Canonical terminology locks (preventing drift across sections).
- Fact registry & cross-section contradiction detection.
- Citation continuity & cross-reference integrity.
- Persistent revision manifests with clean resumption after interruption.
- Independent editorial verification pass.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass(frozen=True)
class SectionSpec:
    section_id: str
    title: str
    dependencies: tuple[str, ...] = ()
    required_citations: tuple[str, ...] = ()
    target_tokens: int = 1200


@dataclass
class SectionState:
    section_id: str
    title: str
    text: str = ""
    version: int = 0
    citations: list[str] = field(default_factory=list)
    facts_asserted: dict[str, str] = field(default_factory=dict)
    status: str = "pending"           # pending | drafted | verified


@dataclass(frozen=True)
class EditorialIssue:
    severity: str                     # error | warning
    section_id: str
    code: str
    message: str


class LongDocumentArtifact:
    """Persistent, versioned state container for long-horizon multi-session document generation."""

    def __init__(
        self,
        doc_id: str,
        specs: Sequence[SectionSpec],
        terminology: dict[str, tuple[str, ...]] | None = None,
    ) -> None:
        self.doc_id = doc_id
        self.specs: dict[str, SectionSpec] = {s.section_id: s for s in specs}
        self.terminology: dict[str, tuple[str, ...]] = terminology or {}  # preferred -> forbidden synonyms
        self.sections: dict[str, SectionState] = {
            s.section_id: SectionState(s.section_id, s.title) for s in specs
        }
        self.revision_log: list[dict[str, Any]] = []

    def build_section_context(self, section_id: str) -> dict[str, Any]:
        """Build minimal, deterministic context packet for drafting or revising one section."""
        spec = self.specs[section_id]
        dep_summaries = {}
        dep_facts: dict[str, str] = {}
        for dep_id in spec.dependencies:
            st = self.sections[dep_id]
            dep_summaries[dep_id] = {
                "title": st.title,
                "version": st.version,
                "excerpt": st.text[:280],
                "citations": list(st.citations),
            }
            dep_facts.update(st.facts_asserted)
        return {
            "doc_id": self.doc_id,
            "section_id": section_id,
            "title": spec.title,
            "required_citations": list(spec.required_citations),
            "locked_terminology": list(self.terminology.keys()),
            "dependency_summaries": dep_summaries,
            "established_facts": dep_facts,
        }

    def commit_section(
        self,
        section_id: str,
        text: str,
        *,
        citations: Sequence[str],
        facts_asserted: dict[str, str] | None = None,
        change_note: str = "draft",
    ) -> int:
        st = self.sections[section_id]
        st.text = text
        st.version += 1
        st.citations = list(citations)
        st.facts_asserted = dict(facts_asserted or {})
        st.status = "drafted"
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        self.revision_log.append({
            "rev": len(self.revision_log) + 1,
            "section_id": section_id,
            "section_version": st.version,
            "digest": digest,
            "note": change_note,
        })
        return st.version

    def next_unfinished_section(self) -> str | None:
        """Resume pointer after interruption: returns first pending section whose dependencies are drafted."""
        for sid, spec in self.specs.items():
            if self.sections[sid].status == "pending":
                if all(self.sections[d].status in ("drafted", "verified") for d in spec.dependencies):
                    return sid
        return None

    def verify_independently(self) -> list[EditorialIssue]:
        """Independent editorial verification across terminology, cross-refs, citations, and facts."""
        issues: list[EditorialIssue] = []
        global_facts: dict[str, tuple[str, str]] = {}

        for sid, spec in self.specs.items():
            st = self.sections[sid]
            if not st.text.strip():
                issues.append(EditorialIssue("error", sid, "E-EMPTY-SECTION", f"Section {sid} has not been drafted"))
                continue
            # 1. Required citation continuity
            for req_cit in spec.required_citations:
                if req_cit not in st.citations and req_cit not in st.text:
                    issues.append(
                        EditorialIssue("error", sid, "E-MISSING-CITATION", f"Missing required citation {req_cit}")
                    )
            # 2. Terminology drift check
            lower = st.text.lower()
            for preferred, forbidden_list in self.terminology.items():
                for bad in forbidden_list:
                    if re.search(rf"\b{re.escape(bad.lower())}\b", lower):
                        issues.append(
                            EditorialIssue(
                                "warning",
                                sid,
                                "W-TERM-DRIFT",
                                f"Used non-canonical term {bad!r} instead of locked term {preferred!r}",
                            )
                        )
            # 3. Cross-reference check [sec:...]
            for ref in re.findall(r"\[sec:([a-zA-Z0-9_.-]+)\]", st.text):
                if ref not in self.specs:
                    issues.append(
                        EditorialIssue("error", sid, "E-BROKEN-XREF", f"Broken cross-reference [sec:{ref}]")
                    )
            # 4. Cross-section factual contradiction check
            for fk, fv in st.facts_asserted.items():
                if fk in global_facts and global_facts[fk][1] != fv:
                    prev_sid, prev_val = global_facts[fk]
                    issues.append(
                        EditorialIssue(
                            "error",
                            sid,
                            "E-FACT-CONTRADICTION",
                            f"Fact {fk!r}={fv!r} contradicts {prev_sid} ({prev_val!r})",
                        )
                    )
                else:
                    global_facts[fk] = (sid, fv)

            if not any(i.section_id == sid and i.severity == "error" for i in issues):
                st.status = "verified"

        return issues

    def manifest(self) -> dict[str, Any]:
        m = {
            "doc_id": self.doc_id,
            "sections": {
                sid: {"version": st.version, "status": st.status, "citations": st.citations}
                for sid, st in sorted(self.sections.items())
            },
            "revisions": len(self.revision_log),
        }
        m["manifest_sha256"] = hashlib.sha256(json.dumps(m, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        return m
