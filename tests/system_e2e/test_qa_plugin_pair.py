"""Temporary paired product check on the reviewed core and catalog-installed Hub release.

Send, admission and accounting use the isolated server. The indirect Reply case seeds
isolated dialogue stores for both stored act orders and both placements of the quoted
target, visible at opening and one conversation page earlier, so it can fix the write order
without racing a web turn.
It exercises the real source reader and installed plugin, with a small PluginAPI
adapter to the same loopback evaluator. The other cases exercise the live host doors.
"""
from __future__ import annotations

import contextlib
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import re
import socket
import subprocess
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from websockets.sync.client import connect

from ouroboros.contracts.model_routing import (
    MODEL_ROUTE_SCHEMA, check_messages, check_route_request, route_answer, source_page,
)
from ouroboros.extension_loader import extension_surface_name
from ouroboros.platform_layer import process_start_time
from ouroboros.process_containment import CONTAINMENT_ENV_PREFIX, pids_with_env_marker
from ouroboros.server_process import read_verified_service_binding
from ouroboros.skill_source_catalog import tree_release_digest
from ouroboros.usage_accounting import read_usage_records
from tests.candidate_checkout import require_candidate_interpreter
from tests.system_e2e import harness as H
from tests.system_e2e.test_system_scenarios_w6 import _WsFrames

pytestmark = [pytest.mark.integration, pytest.mark.timeout(240, method="signal")]

HUB_SKILL = "model-router"
HUB_ROUTER = HUB_SKILL + ":contextual"
SECOND_SKILL = "pair_probe"
SECOND_ROUTER = SECOND_SKILL + ":pick"
FAST, DEEP, JUDGE, OTHER_JUDGE, TEXT_MODEL = (
    "pair-fast", "pair-deep", "pair-judge", "pair-other-judge", "pair-text",
)
BASE_MODEL = "mock-model"
SEED_FAST, SEED_DEEP = "Draft proposal A.", "Draft proposal B."
PROPOSAL_FAST = "I propose a quick rename of the reading room."
PROPOSAL_DEEP = "I propose a careful audit of the cabinet inventory."
SHORT = "Proceed."
FILE_NAME = "inventory-note.txt"
FILE_TEXT = "Include the careful audit of the cabinet inventory.\nCheck the shelf ledger too."
FILE_REQUEST = "Choose the reviewer after reading the attached inventory note."
BUSY = "Open a separate cabinet-audit work item; keep this chat on the quick rename."
STEER = "For this chat only, keep the old room label as an alias."
OBJECTIVE = "Run a careful audit of the cabinet inventory for the West Reading Room."
SWAP_REQUEST = "Pick a model for lamp inventory."
STOP_REQUEST = "The stopped turn would need the careful audit."
TOOL_REQUEST = "Summarize this short shelf note using the plugin."
TOOL_INPUT = "Two atlases moved to shelf C."
ALT_WIRE = "PAIR ALTERNATE ROUTER\n"
TOOL_WIRE = "PAIR TEXT TOOL\n"
TOOL_COST = 0.017
TOOL_NAME = extension_surface_name(SECOND_SKILL, "summarize")
CAPABILITIES = {HUB_SKILL: {"model_router", "ask_model", "read_sources"},
                SECOND_SKILL: {"tool", "model_router", "ask_model"}}
RULES = (
    "Use Quick for a rename, and Careful for a careful audit. For Proceed, read its exact linked proposal. "
    "For a new cabinet audit started by the agent, use its assignment. Read an inventory attachment before choosing."
)
ORDER_RULES = "Follow the later of the correction and the linked card decision about the cabinet plan."
ORDER_ROOM = "Cabinet notes"
ORDER_REQUEST = "Follow the confirmed cabinet plan."
ORDER_MESSAGE = "The cabinet plan is ready for a decision."
ORDER_EXCERPT = "cabinet plan"
ORDER_QUESTION = "Which cabinet plan should we use?"
ORDER_APPROVAL = "Use Careful to check the whole cabinet ledger."
ORDER_CORRECTION = ("Retain the shelf labels for comparison.\n" * 30) + "Use Quick to rename the shelf labels."
ORDER_TS = "2026-01-01T00:00:05+00:00"
ORDER_TS_OFF = "2026-01-01T00:00:28+00:00"   # the shared act second when the target sits one page earlier

SECOND_MANIFEST = '''---
name: pair_probe
description: Synthetic router and one text tool for the paired QA check.
version: 0.1.0
type: extension
entry: plugin.py
plugin_api: "2.8"
permissions: [tool, model_router, ask_model]
---
# Pair Probe
An in-memory fixture with no provider key or its own transport.
'''
SECOND_PLUGIN = '''import json


def register(api):
    def pick(request):
        answer = api.ask_model([{"role": "user", "content": "PAIR ALTERNATE ROUTER\\n" + request["work"]["text"]}])
        match = next((item for item in request["options"] if item["available"] and item["id"] == answer["text"]), None)
        return {"option": match["id"], "reason": "The replacement skill picked Careful."} if match else None

    def summarize(ctx, text):
        return json.dumps(api.ask_model([{"role": "user", "content": "PAIR TEXT TOOL\\n" + text}], max_tokens=64))

    api.register_model_router("pick", pick, title="Pair Probe", timeout_sec=60)
    api.register_tool("summarize", summarize, description="Summarize a synthetic shelf note.",
                      schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]})
'''


def route(model):
    return "openai-compatible::" + model


def user_text(body):
    return "\n".join(H.message_text(m) for m in body.get("messages", ()) if m.get("role") == "user")


def blocks(body):
    """Read the received evaluator envelope, never the application's router object."""
    text = user_text(body)
    code = re.match(r"Block code for this request: ([A-Za-z0-9_-]+)\n", text)
    assert code, "Contextual evaluator envelope was absent"
    tag = re.escape(code[1])
    pattern = re.compile(rf"^<<<{tag} ([A-Z_]+)([^\n]*)>>>\n(.*?)\n<<<{tag} END>>>$", re.M | re.S)
    out = []
    for label, head, content in pattern.findall(text):
        attrs = {}
        while head:
            key = re.match(r" ([a-z_]+)=", head)
            assert key, "Invalid attribute in the received envelope"
            attrs[key[1]], end = json.JSONDecoder().raw_decode(head, key.end())
            head = head[end:]
        out.append((label, attrs, content))
    assert out
    return out


def only(items, label):
    return [item for item in items if item[0] == label]


def choose(rows, name):
    option, = [attrs for _, attrs, _ in only(rows, "OPTION") if attrs.get("name") == name]
    assert option.get("available") is True
    return {"verdict": "choose", "option": option["handle"], "enough": True,
            "reason": f"The supplied evidence calls for {name}."}


def order_answer(rows, body):
    # The stub knows the synthetic words, never the fixture's insertion order or expected selection.
    assert only(rows, "RULES")[0][2] == ORDER_RULES
    assert only(rows, "ROOM")[0][1] == {"kind": "project", "name": ORDER_ROOM}
    correction, = only(rows, "CORRECTION")
    _, edit, words = correction
    assert edit.get("replies_to_previous") is True
    assert edit.get("after_order") == 1 and edit.get("ts") in (ORDER_TS, ORDER_TS_OFF)
    assert [text for _, _, text in only(rows, "REPLY_EXCERPT")] == [ORDER_EXCERPT]
    quote, = [row for row in only(rows, "REPLY_TARGET") if row[1].get("quoted") is True]
    assert quote[2] == ORDER_MESSAGE and quote[1].get("handle") and "replies_to" not in quote[1]
    linked = [row for row in only(rows, "ROW") + only(rows, "EARLIER_ROW") if row[2] == ORDER_MESSAGE]
    unread = only(rows, "EARLIER_ROWS")
    decisions = only(rows, "DECISION")

    def read(*handles):
        readable = re.search(r"^Readable handles: ([^\n]+)\.$", user_text(body), re.M)
        assert readable and len(set(handles)) == len(handles) and set(handles) <= set(readable[1].split(", "))
        return {"verdict": "read", "read": list(handles)}

    if not linked:
        # The quoted target is off the opening page: its quote is already read, the page holding it is not.
        page, = unread
        assert page[1].get("cut_off") is True and quote[1].get("out_of_page") is True
        assert edit.get("cut_off") is True and not decisions and words != ORDER_CORRECTION
        return read(page[1]["handle"], edit["handle"])
    row, = linked
    assert row[1].get("has_reply") is True and row[1].get("handle") == quote[1].get("handle")
    if edit.get("cut_off") is True:
        assert not unread and not decisions and "replies_to" not in row[1] and words != ORDER_CORRECTION
        assert quote[1].get("out_of_page") is None
        return read(row[1]["handle"], edit["handle"])
    assert not unread and words == ORDER_CORRECTION and "replies_to" not in edit
    if not decisions:
        assert "replies_to" in row[1]
        handle = row[1]["replies_to"]
        later, = [item for item in only(rows, "REPLY_TARGET") if item[1].get("handle") == handle]
        assert later[1].get("cut_off") is True and later[1].get("quoted") is not True
        readable = re.search(r"^Readable handles: ([^\n]+)\.$", user_text(body), re.M)
        assert readable and row[1]["handle"] not in readable[1].split(", ")
        return read(handle)
    decision, = decisions
    _, pick, text = decision
    terms = json.loads(text)
    assert terms["question"] == ORDER_QUESTION + "\n1. Rename labels\n2. Audit ledger"
    assert "pressed option 2" in terms["answer"] and terms["answer"].endswith(ORDER_APPROVAL)
    assert pick["after_opening"] is True and pick["ts"] == edit["ts"]
    assert pick["handle"] == row[1]["replies_to"] and "after_order" not in pick and not pick.get("cut_off")
    slot = pick["after_slot"]
    assert type(slot) is int and slot in (0, 1)
    decision_last = slot == edit["after_order"]
    assert (rows.index(decision) > rows.index(correction)) is decision_last
    return choose(rows, "Careful" if decision_last else "Quick")


def evaluator_answer(body):
    rows = blocks(body)
    message = "\n".join(item[2] for item in only(rows, "MESSAGE"))
    if message == ORDER_REQUEST:
        return order_answer(rows, body)
    assert only(rows, "RULES")[0][2] == RULES
    if message == SHORT:
        linked, = [row for row in rows if row[1].get("reply_target") is True]
        assert linked[2] in (PROPOSAL_FAST, PROPOSAL_DEEP), "Only the linked proposal can decide Proceed"
        name = "Careful" if linked[2] == PROPOSAL_DEEP else "Quick"
    elif message == FILE_REQUEST:
        _, attrs, contents = only(rows, "ATTACHMENT")[0]
        if attrs.get("cut_off") is True:
            handle = attrs["handle"]
            readable = re.search(r"^Readable handles: ([^\n]+)\.$", user_text(body), re.M)
            assert readable and handle in readable[1].split(", ") and FILE_TEXT not in contents
            return {"verdict": "read", "read": [handle]}
        assert contents == FILE_TEXT
        name = "Careful"
    elif only(rows, "OBJECTIVE") and only(rows, "OBJECTIVE")[0][2] == OBJECTIVE:
        name = "Careful"
    elif message == BUSY:
        name = "Quick"
    elif message == STOP_REQUEST:
        name = "Careful"
    else:
        raise AssertionError("Unexpected evaluator request")
    return choose(rows, name)


class PairModel(H.ScriptedStubModel):
    def __init__(self):
        super().__init__(model_ids=[FAST, DEEP, JUDGE, OTHER_JUDGE, TEXT_MODEL],
                         final_answer="Pair QA complete.", select_retained=True)
        self.steps = {}

    @contextlib.contextmanager
    def script_for(self, opening, *steps):
        with self._lock:
            assert opening not in self.steps
            self.steps[opening] = list(steps)
        try:
            yield
            assert not self.steps[opening], "An expected lead step was not requested"
        finally:
            with self._lock:
                self.steps.pop(opening)

    def _next_step(self, body):
        for opening, steps in self.steps.items():
            if steps and opening in H.body_text(body):
                return steps.pop(0)
        return None

    def _answer(self, body, seq):
        model = body["model"]
        if model in (JUDGE, OTHER_JUDGE, TEXT_MODEL):
            assert not body.get("tools"), "A plain model binding received agent tools"
            if model == JUDGE:
                return "evaluator", {"role": "assistant", "content": json.dumps(evaluator_answer(body))}
            if model == OTHER_JUDGE:
                assert user_text(body) == ALT_WIRE + SWAP_REQUEST
                return "alternate", {"role": "assistant", "content": "careful"}
            assert user_text(body) == TOOL_WIRE + TOOL_INPUT
            return "text", {"role": "assistant", "content": f"Shelf-note receipt {seq}."}
        assert model in (BASE_MODEL, FAST, DEEP), "Unexpected model on the loopback wire"
        return super()._answer(body, seq)

    def _completion(self, body):
        # Like the harness, use the same envelopes for JSON and SSE. Give each response a unique measured token
        # count so the real usage row can be joined to this physical request without any guessed time window.
        with self._lock:
            seq = len(self.calls) + 1
            # Count a request even when the response script fails. A negative witness must not pass after an HTTP 500.
            self.calls.append(("fixture_error", body, seq))
            kind, message = self._answer(body, seq)
            self.calls[-1] = (kind, body, seq)
        usage = {"prompt_tokens": 3000 + seq, "completion_tokens": 5, "total_tokens": 3005 + seq}
        if kind == "text":
            usage["cost"] = TOOL_COST
        return {"id": f"pair-{seq}", "object": "chat.completion", "model": body["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}], "usage": usage}

    def cursor(self):
        with self._lock:
            return len(self.calls)

    def since(self, cursor, model=None):
        with self._lock:
            return [(kind, body, seq) for kind, body, seq in self.calls[cursor:]
                    if model is None or body["model"] == model]


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True, timeout=90).strip()


def subject(path, commit, tree):
    assert re.fullmatch(r"[0-9a-f]{40}", commit) and re.fullmatch(r"[0-9a-f]{40}", tree)
    assert git(path, "rev-parse", "HEAD") == commit
    assert git(path, "rev-parse", "HEAD^{tree}") == tree
    assert not git(path, "status", "--porcelain", "--untracked-files=all"), "Subject checkout changed"


class Stand:
    def __init__(self, server, http, model):
        self.server, self.http, self.model = server, http, model
        self.data = Path(server.data_root)
        self.oracle = H.ArtifactOracle(self.data)

    def api(self, method, path, **kwargs):
        r = self.http.request(method, path, **kwargs)
        assert r.status_code == 200, r.status_code
        result = r.json()
        assert isinstance(result, dict) and result.get("ok") is not False
        return result

    def confirmed(self, path, payload, *, new_binding=None):
        first = self.http.post(path, json={**payload, "recipient_confirmation": {"preview": True}})
        if first.status_code == 200:
            assert new_binding is None, "A new plugin binding did not request recipient confirmation"
            return first.json()
        assert first.status_code == 409, first.status_code
        shown = first.json()
        assert shown["code"] == "remote_recipient_preview" and shown["saved"] is False
        preview = shown["recipients"]
        assert all(row["source"] == self.model.base_url.removesuffix("/v1") for row in preview["recipients"])
        if new_binding is not None:
            sends = {(send["scope"], send.get("skill"), send["model"])
                     for row in preview["recipients"] for send in row["sends"]}
            assert new_binding in sends and preview["needed"] is True and preview["fingerprint"]
        if fingerprint := preview["fingerprint"]:
            assert preview["recipients"]
            assert re.fullmatch(r"[0-9a-f]{32}", fingerprint)
            payload = {**payload, "recipient_confirmation": {"fingerprint": fingerprint}}
        return self.api("POST", path, json=payload)

    def state(self):
        return self.api("GET", "/api/state")

    def choice(self, kind, **fields):
        reply = self.confirmed("/api/owner/chat-model", {"scope": "main_chat", "kind": kind, **fields})
        assert reply["model_choice"]["kind"] == kind
        if kind == "model":
            assert reply["model_choice"]["model"] == fields["model"]

    def policy(self, *, new_binding=None, **change):
        revision = self.state()["model_routing"]["revision"]
        return self.confirmed("/api/model-routing", {"if_unchanged": revision, **change},
                              new_binding=new_binding)["model_routing"]

    def rules(self, router=HUB_ROUTER, evaluator=JUDGE, *, rules=RULES,
              reads=("conversation", "attachments"), fresh=False):
        profile = self.policy(new_binding=("router", router, route(evaluator)) if fresh else None, policy={
            "router": router, "rules": rules, "evaluator": {"model": route(evaluator), "use_local": False},
            "options": [{"id": key, "name": name, "model": route(model), "use_local": False}
                        for key, name, model in [("quick", "Quick", FAST), ("careful", "Careful", DEEP)]],
            "default": "quick", "reads": list(reads),
        })
        assert not profile["policy_needs_confirmation"]
        self.choice("rules", routing_revision=profile["revision"])
        return profile

    def skill(self, name):
        listing = self.api("GET", "/api/extensions")
        rows = listing["skills"]
        return next((row for row in rows if row.get("name") == name), {})

    def toggle(self, name, digest, enabled):
        self.api("POST", f"/api/skills/{name}/toggle", json={"enabled": enabled, "expected_content_hash": digest})

    def enable(self, name, digest):
        row = self.skill(name)
        grants = row["grants"]
        assert not row["enabled"] and not row["live_loaded"] and not row["dispatch_live"]
        assert row["content_hash"] == digest and row["reviewed_content_hash"] == digest
        assert row["review_status"] == "clean" and row["executable_review"] is True and not row["review_stale"]
        # The exact reviewed manifest carries extension capabilities; in this host these are not
        # separately grantable permissions. Prove that from the fresh row, with auto-grant disabled.
        assert set(row["permissions"]) == CAPABILITIES[name]
        assert all(grants[key] == [] for key in ("requested_keys", "granted_keys", "missing_keys",
                                                "requested_permissions", "granted_permissions", "missing_permissions"))
        self.toggle(name, digest, True)
        assert H.wait_until(lambda: (row := self.skill(name)) and row["enabled"] and
                            row["content_hash"] == digest and row["live_loaded"], 75), "Skill did not load"

    def local_skill(self, name, path):
        digest = tree_release_digest(path, bucket="external")
        reviewed = self.api("POST", f"/api/skills/{name}/review", json={}, timeout=180)
        assert reviewed["status"] == "clean"
        self.enable(name, digest)
        return digest

    def installed_hub(self, hub, commit):
        assert not self.skill(HUB_SKILL)
        source_path = hub / "skills" / HUB_SKILL
        target = self.data / "skills" / "ouroboroshub" / HUB_SKILL
        assert not target.exists()
        entry = json.loads((hub / "entries" / (HUB_SKILL + ".json")).read_text(encoding="utf-8"))
        assert entry["name"] == HUB_SKILL and entry["source"] == {"kind": "hosted", "path": "skills/model-router"}
        catalog_digest = entry["digest"]
        assert tree_release_digest(source_path, bucket="ouroboroshub") == catalog_digest
        location = hub.as_uri()
        source = self.api("POST", "/api/skill-sources",
                          json={"url": location, "revision": commit, "name": "Pair QA Hub", "trust": "review"})["source"]
        assert (source["kind"], source["url"], source["commit"], source["trust"]) == ("hub", location, commit, "review")
        item_id = source["id"] + "/" + HUB_SKILL

        def offer():
            r = self.http.get("/api/skill-catalog/item/" + item_id)
            if r.status_code == 404:
                return None
            assert r.status_code == 200
            return r.json()["item"]

        item = H.wait_until(offer, 60)
        assert item and item["id"] == item_id and item["digest"] == catalog_digest and item["source_key"]
        accepted = self.api("POST", "/api/skill-catalog/install", json={
            "id": item_id, "expected_source_key": item["source_key"], "expected_digest": catalog_digest,
            "turn_on_when_ready": False,
        })
        assert accepted["ok"] is True and accepted["basis"] == "review" and accepted["name"] == HUB_SKILL
        assert accepted["job_id"] and not accepted.get("already_installed")

        def landed():
            queue = self.api("GET", "/api/skills/lifecycle-queue")["events"]
            job = next((row for row in queue if row.get("id") == accepted["job_id"]), {})
            assert job.get("status") not in ("failed", "cancelled"), job.get("status")
            return job if job.get("status") == "succeeded" else None

        job = H.wait_until(landed, 90)
        assert job and job["target"] == HUB_SKILL and job["kind"] == "install"
        same_payload(source_path, target)
        assert tree_release_digest(target, bucket="ouroboroshub") == catalog_digest
        # A review-source install owns this review. Observe it rather than dispatching it a second time.
        row = H.wait_until(lambda: (row := self.skill(HUB_SKILL)) and row.get("review_status") == "clean"
                           and row.get("reviewed_content_hash") == catalog_digest
                           and row.get("executable_review") is True and not row.get("review_stale") and row, 180)
        assert row and not row["enabled"]
        assert row["install"]["source"]["id"] == source["id"] and row["install"]["basis"] == "review"
        release = row["install"]["release"]
        assert (release["digest"], release["commit"]) == (catalog_digest, commit)
        self.enable(HUB_SKILL, catalog_digest)
        return catalog_digest

    def received(self):
        return [row["task"] for row in self.oracle.events("task_received") if isinstance(row.get("task"), dict)]

    def find_turn(self, message_id):
        return next((task for task in self.received() if
                     ((task.get("metadata") or {}).get("origin_message_ref") or {}).get("client_message_id") == message_id), None)

    def turn(self, message_id):
        found = H.wait_until(lambda: self.find_turn(message_id), 60)
        assert found and found.get("_is_direct_chat") is True, "Send did not open an ordinary conversation turn"
        return found["id"]

    def result(self, task_id, *, status="completed"):
        result = H.wait_durable_result(self.oracle, task_id, timeout=95)
        assert result["status"] == status
        return result

    def leads(self, cursor, expected, *, selected=False):
        # After all scenario works settle, account for the entire tool-bearing wire slice.
        # Filtering by task first would drop an extra request with no receipt or a foreign task id.
        wire = [(body, 3000 + seq) for kind, body, seq in self.model.since(cursor)
                if body.get("tools") and kind not in H.REVIEW_KINDS]
        by_tokens = {tokens: [] for _, tokens in wire}
        for row in read_usage_records(self.data):
            if row.get("prompt_tokens") in by_tokens:
                by_tokens[row["prompt_tokens"]].append(row)
        calls = {task_id: [] for task_id in expected}
        for body, tokens in wire:
            matches = by_tokens[tokens]
            assert len(matches) == 1, "A physical lead request has no unique usage receipt"
            row, = matches
            task_id = row.get("task_id")
            assert task_id in expected and row.get("state") == "settled" and row.get("attempt_id")
            assert row.get("completion_tokens") == 5 and body["model"] == expected[task_id]
            calls[task_id].append(body)
        for task_id, model in expected.items():
            assert calls[task_id], "The expected work did not make a lead request"
            if selected:
                result = self.api("GET", f"/api/tasks/{task_id}")["model_routing_result"]
                assert (result["status"], result["model"]) == ("selected", route(model))
        return calls


def same_payload(source, target):
    assert target.is_dir() and source.is_dir()
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        assert not path.is_symlink() and not (target / relative).is_symlink()
        if path.is_file():
            assert (target / relative).read_bytes() == path.read_bytes(), f"Different payload file: {relative}"


@pytest.fixture(scope="module")
def stand(tmp_path_factory):
    assert os.environ.get("OUROBOROS_E2E_DEEP") == "mock" and os.environ.get("PAIR_INSTALL") == "catalog"
    assert os.uname().sysname == "Linux" and {name for _, name in socket.if_nameindex()} == {"lo"}, (
        "Use the fresh loopback-only Linux network namespace")
    scratch = Path(os.environ["OUROBOROS_TEST_TEMP_ROOT"]).resolve(strict=True)
    token, = [key for key, value in os.environ.items() if key.startswith(CONTAINMENT_ENV_PREFIX) and value == "1"]
    assert process_start_time(os.getpid()) and os.getpid() in (pids_with_env_marker(token) or []), (
        "No positive process birth/custody evidence")
    assert not os.environ.get("OBO_ALLOW_EVOLVED_VOLUME")
    hub = Path(os.environ["PAIR_HUB"]).resolve(strict=True)
    hub_sha, hub_tree = os.environ["PAIR_HUB_SHA"], os.environ["PAIR_HUB_TREE"]
    core_sha, core_tree = os.environ["PAIR_CORE_SHA"], os.environ["PAIR_CORE_TREE"]
    subject(hub, hub_sha, hub_tree)
    assert git(H.REPO_ROOT, "rev-parse", "--is-shallow-repository") == "false"
    assert git(H.REPO_ROOT, "rev-parse", "HEAD") == os.environ["GITHUB_SHA"]
    assert git(H.REPO_ROOT, "rev-list", "--parents", "-n", "1", "HEAD") == f"{os.environ['GITHUB_SHA']} {core_sha}"
    root = tmp_path_factory.mktemp("p")
    assert root.resolve().is_relative_to(scratch) and not root.resolve().is_relative_to(H.REPO_ROOT)
    with pytest.MonkeyPatch.context() as patch, PairModel() as model:
        patch.setenv("OUROBOROS_DISABLE_MANAGED_UPDATES", "1")
        patch.setenv("GIT_ALLOW_PROTOCOL", "file")
        checkout = H.clone_repo(root)
        git(checkout, "switch", "--detach", core_sha)
        subject(checkout, core_sha, core_tree)
        assert not git(checkout, "remote")
        require_candidate_interpreter(checkout=checkout)
        settings = H.keyless_settings(
            model, OUROBOROS_RUNTIME_MODE="pro", OUROBOROS_MODEL_MAX_CONCURRENCY=4,
            OUROBOROS_HUB_CATALOG_URL=model.base_url + "/unused-catalog.json",
            OUROBOROS_CLAWHUB_REGISTRY_URL=model.base_url + "/unused-registry",
            OUROBOROS_SKILL_SOURCES=json.dumps([
                {"id": "builtin", "kind": "builtin", "name": "Built in", "trust": "trusted", "confirmed": True},
            ]), OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS="false",
        )
        server = H.start_server(checkout, root / "s", settings, ready_timeout=100)
        try:
            data = Path(server.data_root).resolve(strict=True)
            assert data.is_relative_to(root.resolve())
            preset = json.loads((data / "settings.json").read_text(encoding="utf-8"))
            assert preset["OUROBOROS_RUNTIME_MODE"] == "pro"
            assert preset["OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS"] == "false"
            assert preset["OPENAI_COMPATIBLE_BASE_URL"] == model.base_url
            binding = read_verified_service_binding(Path(server.data_root), "main")
            assert binding["pid"] == server.proc.pid and server.base_url == f"http://127.0.0.1:{binding['port']}"
            assert server.attestation["repo_head"] == core_sha and not server.attestation["overridden"]
            with httpx.Client(base_url=server.base_url, trust_env=False, follow_redirects=False, timeout=35) as http:
                value = Stand(server, http, model)
                value.hub_digest = value.installed_hub(hub, hub_sha)
                yield value
        finally:
            server.stop()
            assert not server.stop_unconfirmed and server.proc.returncode is not None, "Owned server exit unconfirmed"
            subject(checkout, core_sha, core_tree)
            subject(hub, hub_sha, hub_tree)
            assert "fixture_error" not in {kind for kind, _, _ in model.since(0)}, "A wire request failed its fixture checks"


@pytest.fixture(scope="module")
def second(stand):
    assert not stand.skill(SECOND_SKILL)
    path = stand.data / "skills" / "external" / SECOND_SKILL
    path.mkdir(parents=True)
    (path / "SKILL.md").write_text(SECOND_MANIFEST, encoding="utf-8")
    (path / "plugin.py").write_text(SECOND_PLUGIN, encoding="utf-8")
    return stand.local_skill(SECOND_SKILL, path)


@pytest.fixture
def send(stand):
    with connect(H.ws_url(stand.server), open_timeout=20, proxy=None) as ws, _WsFrames(ws):
        def message(text, **fields):
            message_id = "pair-" + uuid4().hex
            ws.send(json.dumps({"type": "chat", "content": text, "chat_id": 1,
                                "client_message_id": message_id, **fields}))
            return message_id
        yield message


def test_hub_installed(stand, record_property):
    row = stand.skill(HUB_SKILL)
    assert row["enabled"] and row["live_loaded"] and row["payload_root"] == "skills/ouroboroshub/model-router"
    assert any(row["id"] == HUB_ROUTER and row["available"] for row in stand.state()["model_routing"]["routers"])
    record_property("install_path", "catalog")
    record_property("payload_digest", stand.hub_digest)


def test_same_reply_uses_linked_proposal(stand, send):
    stand.choice("main")
    for seed, proposal in [(SEED_FAST, PROPOSAL_FAST), (SEED_DEEP, PROPOSAL_DEEP)]:
        with stand.model.script_for(seed, {"final": proposal}):
            assert proposal in str(stand.result(stand.turn(send(seed)))["result"])

    def proposals():
        history = stand.api("GET", "/api/chat/history", params={"chat_id": 1, "limit": 60})["messages"]
        found = {}
        for row in history:
            text = row.get("text") or row.get("content")
            if row.get("role") != "user" and row.get("row_address") and text in (PROPOSAL_FAST, PROPOSAL_DEEP):
                found[text] = row["row_address"]
        return found if len(found) == 2 else None

    links = H.wait_until(proposals, 40)
    assert links, "Both saved proposals must have a real Reply address"
    stand.rules()
    for proposal, model in [(PROPOSAL_FAST, FAST), (PROPOSAL_DEEP, DEEP)]:
        cursor = stand.model.cursor()
        task_id = stand.turn(send(SHORT, reply_to=links[proposal]))
        stand.result(task_id)
        (_, body, _), = stand.model.since(cursor, JUDGE)
        rows = blocks(body)
        assert only(rows, "MESSAGE")[0][2] == SHORT
        assert [content for _, attrs, content in rows if attrs.get("reply_target") is True] == [proposal]
        stand.leads(cursor, {task_id: model}, selected=True)


def ordered_work(root, *, decision_first, off_page=False):
    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.chat_references import ingress_reply, stored_reply
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.work_sources import _PAGE_ROWS
    from supervisor.worker_chat_lane import _seed_task

    project = create_project(root, "cabinet-notes", name=ORDER_ROOM, settings={})
    chat = project["chat_id"]
    asker, quiz = "a" * 16, "b" * 16

    def append(n, text, *, direction="in", **fields):
        row = {"chat_id": chat, "direction": direction, "source": "web", "text": text,
               "ts": f"2026-01-01T00:00:{n:02d}+00:00", "client_message_id": "cabinet-" + uuid4().hex, **fields}
        return dialogue_store.append(root, "chat", row, emit_live=False).row

    def reply(row, **fields):
        return stored_reply(ingress_reply(root, {"reply_to": format_address(row_address(row)), **fields}, route_work=True))

    prior_ref, prior_text = owner_row_source(append(0, "Compare the cabinet plans."))
    bind_task_to_project(root, asker, project["id"], chat, origin={"ref": prior_ref, "text": prior_text})
    question = append(1, ORDER_QUESTION, direction="out", type="quiz", task_id=asker,
                      client_message_id=f"quiz_publication:{asker}:{quiz}",
                      quiz={"quiz_id": quiz, "question": ORDER_QUESTION, "options": ["Rename labels", "Audit ledger"]})
    older = append(2, ORDER_MESSAGE, direction="out", reply_to=reply(question))
    # A full page of plain rows between the target and the opening leaves the target one page earlier.
    for n in range(3, 3 + (_PAGE_ROWS if off_page else 0)):
        append(n, f"Shelf check {n} returned nothing new.", direction="out")
    opening_at = 3 + (_PAGE_ROWS if off_page else 0)
    opening = append(opening_at, ORDER_REQUEST)
    origin, _ = owner_row_source(opening)
    task = _seed_task(chat, ORDER_REQUEST, None, None, {"origin_message_ref": origin, "project_id": project["id"]})
    # The two later acts share one second: 05 visible at opening, 28 behind a full filler page.
    act_n, act_ts = (5, ORDER_TS) if not off_page else (opening_at + 1, ORDER_TS_OFF)

    def decision():
        append(act_n, "Choice saved", direction="out", type="quiz_answer", source="owner_quiz_answer", task_id=asker,
               client_message_id=f"quiz_answer:{asker}:{quiz}", quiz={"quiz_id": quiz, "state": "answered",
                   "answered_index": 1, "answered_at": act_ts, "comment": ORDER_APPROVAL,
                   "publication_chat_id": chat, "publication_evidence": "pre_exposure"})

    if decision_first:
        decision()
    selection = {"text": ORDER_EXCERPT, "start_utf16": ORDER_MESSAGE.index(ORDER_EXCERPT)}  # ASCII fixture
    correction = append(act_n, ORDER_CORRECTION, reply_to=reply(older, reply_excerpt=selection))
    ref, text = owner_row_source(correction)
    assert write_owner_message(root, text, task["id"], client_message_id=correction["client_message_id"],
                               origin_message_ref=ref)
    if not decision_first:
        decision()

    ctx = SimpleNamespace(drive_root=root, current_chat_id=chat, project_id=project["id"], task_id=task["id"],
                          task_metadata=task["metadata"], task_lifecycle_bound=True)
    return task, ctx


def assert_order_wire(stand, view, plugin, policy, option, *, off_page=False):
    data = view.request
    assert data["work"]["reply_to"] is None and data["decisions"] == []
    correction, = data["corrections"]
    assert correction["reply_excerpt"] == ORDER_EXCERPT and correction["truncated"] is True
    assert correction["after_order"] == 1 and ORDER_APPROVAL not in json.dumps(data)
    if off_page:
        # The opening page is a full page of filler rows; the quoted target lives one conversation page earlier.
        assert data["conversation"]["next"] and not [
            row for row in data["conversation"]["rows"] if row["text"] == ORDER_MESSAGE]
        assert correction["reply_to"] and correction["reply_to"] not in {
            row.get("ref") for row in data["conversation"]["rows"]}
    else:
        earlier, = [row for row in data["conversation"]["rows"] if row["text"] == ORDER_MESSAGE]
        assert earlier["has_reply"] is True and correction["reply_to"] == earlier["ref"]
    request = check_route_request({**data, "schema": MODEL_ROUTE_SCHEMA, "rules": policy["rules"],
                                   "model": {"name": policy["evaluator"]["model"], "context_tokens": None},
                                   "default": policy["default"], "options": [
                                       {"id": row["id"], "name": row["name"], "model": row["model"],
                                        "local": row["use_local"], "available": True, "reason": ""}
                                       for row in policy["options"]]})
    handlers, pages = {}, []

    def register(name, handler, **_):
        handlers[name] = handler

    def read(ref, *, start=0, limit=None):
        page = source_page(view.read_source(ref, start=start, limit=limit))
        pages.append(page)
        return json.loads(json.dumps(page))

    def ask(messages):
        response = stand.http.post(stand.model.base_url + "/chat/completions",
                                   json={"model": JUDGE, "messages": check_messages(messages)})
        assert response.status_code == 200, response.status_code
        payload = response.json()
        return {"text": payload["choices"][0]["message"]["content"], "model": payload["model"],
                "truncated": False, "usage": payload["usage"]}

    plugin.register(SimpleNamespace(register_model_router=register, read_source=read, ask_model=ask))
    cursor = stand.model.cursor()
    choice = route_answer(handlers["contextual"](json.loads(json.dumps(request))), request)
    assert choice is not None and choice["option"] == option, "The later owner act did not determine the choice"
    assert [kind for kind, _, _ in stand.model.since(cursor)] == ["evaluator"] * 3
    if off_page:
        outer_page, earlier_page, correction_page, decision_page = pages
        assert [page["kind"] for page in pages] == ["message", "conversation", "message", "decision"]
        # The prefetched quote kept the verified link; the earlier page placed the target as its own row.
        assert outer_page["refs"] == [decision_page["ref"]]
        # The earlier page carries the room's opening request beside the quoted target (the quiz is not
        # an ordinary replica), so it issues several rows: its refs are the refs of every issued row,
        # never an empty page or a single ref.
        rows = json.loads(earlier_page["text"])
        assert rows and len(earlier_page["refs"]) > 1
        assert earlier_page["refs"] == [row["ref"] for row in rows]
        placed, = [row for row in rows if row["ref"] == outer_page["ref"]]
        assert placed["text"] == ORDER_MESSAGE and placed["has_reply"] is True
        neighbor, = [row for row in rows if row["ref"] != outer_page["ref"]]
        assert neighbor["text"] == "Compare the cabinet plans."
        assert correction_page["refs"] == [outer_page["ref"]] == [placed["ref"]]
        assert earlier_page.get("previous") is None
    else:
        old_page, correction_page, decision_page = pages
        assert [page["kind"] for page in pages] == ["message", "message", "decision"]
        assert [old_page["ref"], correction_page["ref"]] == [earlier["ref"], correction["ref"]]
        assert old_page["refs"] == [decision_page["ref"]] and correction_page["refs"] == [earlier["ref"]]
    assert all(page["complete"] and page["next"] is None for page in pages)
    assert view.read_source("work")["sources"]["corrections"][0]["after_order"] == 1


def test_indirect_reply_orders_late_card(stand, tmp_path):
    from ouroboros.install_identity import acting_as

    scratch = Path(os.environ["OUROBOROS_TEST_TEMP_ROOT"]).resolve(strict=True)
    assert tmp_path.resolve().is_relative_to(scratch) and not tmp_path.resolve().is_relative_to(stand.data.resolve())
    profile = stand.rules(rules=ORDER_RULES, reads=("conversation", "decisions"), fresh=True)
    policy = profile["policy"]
    assert policy["evaluator"]["model"] == route(JUDGE) and set(policy["reads"]) == {"conversation", "decisions"}
    entry = stand.data / "skills" / "ouroboroshub" / HUB_SKILL / "plugin.py"
    assert tree_release_digest(entry.parent, bucket="ouroboroshub") == stand.hub_digest
    spec = spec_from_file_location("pair_installed_router", entry)
    assert spec is not None and spec.loader is not None
    plugin = module_from_spec(spec)
    spec.loader.exec_module(plugin)

    from ouroboros.work_sources import open_work_sources

    for decision_first, option in [(True, "quick"), (False, "careful")]:
        for off_page, where in [(False, "opening"), (True, "earlier-page")]:
            root = tmp_path / f"{option}-{where}"
            root.mkdir()
            with acting_as(root):
                task, ctx = ordered_work(root, decision_first=decision_first, off_page=off_page)
                assert_order_wire(stand, open_work_sources(task, ctx=ctx, reads=policy["reads"]),
                                  plugin, policy, option, off_page=off_page)


def test_attachment_read_roundtrip(stand, send):
    stand.rules()
    content = FILE_TEXT.encode("utf-8")
    upload = stand.api("POST", "/api/chat/upload", files={"file": (FILE_NAME, content, "text/plain")})
    assert (upload["display_name"], upload["mime"], upload["size"], upload["sha256"]) == (
        FILE_NAME, "text/plain", len(content), hashlib.sha256(content).hexdigest())
    assert upload["view"]["name"] == FILE_NAME and upload["view"]["available"] is True
    cursor = stand.model.cursor()
    attachment = {"filename": upload["filename"], "display_name": FILE_NAME, "mime": upload["mime"]}
    task_id = stand.turn(send(FILE_REQUEST, attachments=[attachment]))
    stand.result(task_id)
    first, second = [only(blocks(body), "ATTACHMENT")[0] for _, body, _ in stand.model.since(cursor, JUDGE)]
    assert first[1]["cut_off"] is True and first[2] == "(nothing shown)"
    assert second[2] == FILE_TEXT and not second[1].get("cut_off")
    for name, value in [("handle", first[1]["handle"]), ("name", FILE_NAME), ("position", 1), ("total", 1),
                        ("size", len(content))]:
        assert first[1][name] == second[1][name] == value
    stand.leads(cursor, {task_id: DEEP}, selected=True)


def test_busy_chat_start_task_and_clarification(stand, send):
    stand.rules()
    room_name = "West Reading Room"
    project = stand.api("POST", "/api/projects", json={"name": room_name, "no_folder": True})["project"]
    # Ensure the destination follows Main; otherwise an explicit room pin could decide the child by itself.
    changed = stand.confirmed("/api/owner/chat-model", {"project_id": project["id"], "kind": "main"})
    assert changed["model_choice"]["kind"] == "main"
    begin = {"tool": "start_task", "arguments": {"title": "Cabinet audit", "objective": OBJECTIVE,
                                                 "project_id": project["id"]}}
    gate = H.ModelGate(lambda body: body["model"] == FAST and body.get("tools") and BUSY in H.body_text(body), timeout=60)
    cursor = stand.model.cursor()
    stand.model.gate = gate
    try:
        with stand.model.script_for(BUSY, {"tool": "list_files", "arguments": {"path": "docs", "max_entries": 1}}, begin):
            busy_id = stand.turn(send(BUSY))
            assert gate.arrived.wait(45), "The chat never reached a held lead request"
            clarification = send(STEER)

            def accepted():
                return any(STEER == (row.get("text") or row.get("content")) for row in
                           stand.api("GET", "/api/chat/history", params={"chat_id": 1, "limit": 40})["messages"])

            assert H.wait_until(accepted, 20), "The clarification did not enter the chat while the lead was held"
            assert stand.find_turn(clarification) is None
            gate.release.set()
            stand.result(busy_id)
    finally:
        gate.release.set()
        stand.model.gate = None
    assert not gate.timed_out and stand.find_turn(clarification) is None
    assert gate.held == 1 and gate.matched >= 2, "Expected the held lead and a subsequent lead request"
    def new_work():
        return [row for row in stand.received() if row.get("id") != busy_id and OBJECTIVE in json.dumps(row)]

    started, = H.wait_until(new_work, 60)
    started_id = started["id"]
    stand.result(started_id)
    calls = [blocks(body) for _, body, _ in stand.model.since(cursor, JUDGE)]
    assert len(calls) == 2
    assert only(calls[0], "MESSAGE")[0][2] == BUSY
    assert only(calls[1], "OBJECTIVE")[0][2] == OBJECTIVE
    assert only(calls[1], "ROOM")[0][1] == {"kind": "project", "name": room_name}
    assert not any(only(rows, "MESSAGE") and only(rows, "MESSAGE")[0][2] == STEER for rows in calls)
    leads = stand.leads(cursor, {busy_id: FAST, started_id: DEEP}, selected=True)
    assert any(STEER in H.body_text(body) for body in leads[busy_id][1:]), "No next-round clarification on the same work"


@pytest.mark.parametrize("choice, expected", [("model", FAST), ("main", BASE_MODEL)], ids=["explicit", "rules-off"])
def test_owner_choice_skips_router(stand, send, choice, expected):
    stand.rules()  # a valid live router is available, but the owner's subsequent choice wins
    stand.choice(choice, **({"model": route(expected), "use_local": False} if choice == "model" else {}))
    cursor = stand.model.cursor()
    task_id = stand.turn(send("An explicit turn about the cabinet audit."))
    stand.result(task_id)
    assert not stand.model.since(cursor, JUDGE) and not stand.model.since(cursor, OTHER_JUDGE)
    stand.leads(cursor, {task_id: expected})
    assert not stand.api("GET", f"/api/tasks/{task_id}").get("model_routing_result")


def test_stop_before_lead(stand, send):
    stand.rules()
    cursor = stand.model.cursor()
    gate = H.ModelGate(lambda body: body["model"] == JUDGE and STOP_REQUEST in user_text(body), timeout=85)
    stand.model.gate = gate
    try:
        opening = send(STOP_REQUEST)
        assert gate.arrived.wait(45)
        task_id = stand.turn(opening)
        r = stand.http.post(f"/api/tasks/{task_id}/cancel", json={"stop_action_id": "pair-" + uuid4().hex})
        assert r.status_code in (200, 202) and r.json()["ok"] is True and r.json()["task_id"] == task_id
        if r.status_code == 202:
            assert r.json()["cancel_state"] == "pending" and r.json()["reason_code"] == "teardown_unconfirmed"
    finally:
        gate.release.set()
        stand.model.gate = None
    stand.result(task_id, status="cancelled")
    assert H.wait_until(lambda: stand.model.since(cursor, JUDGE), 20)
    assert not gate.timed_out and gate.matched == 1
    assert len(stand.model.since(cursor, JUDGE)) == 1
    assert not [body for _, body, _ in stand.model.since(cursor) if body.get("tools")], "Stop let the lead start"


def test_switch_router_package(stand, send, second):
    stand.rules()
    stand.toggle(HUB_SKILL, stand.hub_digest, False)
    try:
        assert H.wait_until(lambda: (row := stand.skill(HUB_SKILL)) and not row["enabled"] and
                            not row["live_loaded"], 60)
        profile = stand.rules(SECOND_ROUTER, OTHER_JUDGE, fresh=True)
        cursor = stand.model.cursor()
        task_id = stand.turn(send(SWAP_REQUEST))
        stand.result(task_id)
        assert not stand.model.since(cursor, JUDGE)
        (kind, body, _), = stand.model.since(cursor, OTHER_JUDGE)
        assert kind == "alternate" and user_text(body) == ALT_WIRE + SWAP_REQUEST
        stand.leads(cursor, {task_id: DEEP}, selected=True)
        result = stand.api("GET", f"/api/tasks/{task_id}")["model_routing_result"]
        assert result["reason"] == "The replacement skill picked Careful."
        removed = stand.policy(policy=None)
        assert removed["policy"] is None and removed["revision"] != profile["revision"]
        refused = stand.http.post("/api/owner/chat-model", json={"scope": "main_chat", "kind": "rules",
                                                                "routing_revision": removed["revision"]})
        assert refused.status_code == 409 and refused.json()["code"] == "settings_changed_elsewhere"
    finally:
        stand.toggle(HUB_SKILL, stand.hub_digest, True)
        assert H.wait_until(lambda: (row := stand.skill(HUB_SKILL)) and
                            row["enabled"] and (row.get("live_loaded") or row.get("dispatch_live")), 75)


def test_plugin_text_cost(stand, send, second):
    stand.choice("main")
    policy = stand.policy(new_binding=("plugin_tool", SECOND_SKILL, route(TEXT_MODEL)),
                          tool_models={SECOND_SKILL: {"model": route(TEXT_MODEL), "use_local": False, "reads": []}})
    assert SECOND_SKILL not in policy["tool_needs_confirmation"]
    cursor = stand.model.cursor()
    with stand.model.script_for(TOOL_REQUEST, {"tool": TOOL_NAME, "arguments": {"text": TOOL_INPUT}}):
        task_id = stand.turn(send(TOOL_REQUEST))
        stand.result(task_id)
    (kind, body, seq), = stand.model.since(cursor, TEXT_MODEL)
    assert kind == "text" and user_text(body) == TOOL_WIRE + TOOL_INPUT
    assert not stand.model.since(cursor, JUDGE) and not stand.model.since(cursor, OTHER_JUDGE)
    calls = stand.leads(cursor, {task_id: BASE_MODEL})[task_id]
    assert any(f"Shelf-note receipt {seq}." in H.message_text(message) for call in calls
               for message in call["messages"] if message.get("role") == "tool")
    row, = [row for row in read_usage_records(stand.data) if row.get("prompt_tokens") == 3000 + seq]
    assert row["task_id"] == task_id and row["category"] == "extension_model"
    assert row["source"] == "extension_model:" + SECOND_SKILL and row["attempt_id"]
    assert row["state"] == "settled" and row["cost_final"] is True
    assert row["completion_tokens"] == 5 and float(row["cost_usd"]) == pytest.approx(TOOL_COST)
