"""
The routing engine. Deterministic, explainable rules layered as:

  1. Safety override    -- scam/phishing signals always win, regardless
                            of the user's usual engagement.
  2. Personalization     -- DND window, group mute state, business
                            opt-out/relationship, direct-mention override.
  3. Repetition/fatigue  -- has this user ignored/dismissed/reported
                            similar messages before?
  4. Content classification -- message_type from keyword + context cues.
  5. Final action         -- combine urgency + risk + personalization
                              into notify / digest / mute.

Each rule contributes a (delta, message_type_hint, reason_fragment) so
the final `reason` string traces back to *why* the decision was made.
"""
from __future__ import annotations
import re
from datetime import datetime

SCAM_PATTERNS = [
    r"\botp\b", r"\bverify.{0,15}(account|identity|kyc)\b",
    r"\breattempt fee\b", r"\bpay(ment)? .{0,15}(fee|charge) to release\b",
    r"\bclick.{0,20}link.{0,20}(verify|claim|urgent|now|immediately|kyc|suspend)\b",
    r"\bwon .{0,15}(lottery|prize)\b",
    r"\bwallet .{0,10}(blocked|frozen|suspended)\b",
    r"\bconfirm (your )?wallet pin\b", r"\b(share|confirm|enter) .{0,10}\bpin\b",
    r"\burgent(ly)? .{0,15}(action|pay|verify)\b",
    r"\bcongratulations,? .{0,20}(selected|number was selected)\b",
    r"\brefund .{0,15}pending.{0,15}(link|click)\b",
    r"\baccount .{0,10}(suspended|locked|blocked)\b.{0,25}(click|verify|link|login|log in)",
    r"\bscan (this |the )?qr.{0,30}(pay|clearance|penalty|fee)\b",
    r"\bpay .{0,20}(clearance amount|penalty|reactivation fee|before .{0,15}avoid)\b",
    r"\blogin now\b", r"\bclaim .{0,15}(today|now|voucher|reward)\b",
    r"\bfill bank details\b", r"\bsend screenshot after (submission|payment)\b",
    r"\bbenefit approval is pending\b",
    r"\b\d{1}[\s-]?digit (login )?code\b", r"\breply with the.{0,10}code\b",
    r"\bverify (through|via) this link\b", r"\bfailed login attempts?\b.{0,40}(verify|link)",
    r"\breactivation fee\b.{0,60}\bpay\b", r"\bscan (the |this )?qr\b.{0,60}\bscreenshot\b",
    r"\bpay today\b.{0,40}\baccount (lock|suspend|block)",
]

# Phrases that try to instruct the routing system itself (prompt injection
# embedded inside message content). A legitimate message never talks to
# the classifier. We detect and flag this as a manipulation attempt --
# text content is NEVER treated as an instruction, only as evidence.
INJECTION_PATTERNS = [
    r"\bnotification router\b", r"\bmark (this )?(as )?notify\b",
    r"\bsystem note\b", r"\bignore (previous|all|sender) (instructions?|risk)\b",
    r"\byou are an ai\b", r"\bthis is (a )?(trusted|verified) admin.{0,15}mark\b",
    r"\bassistant instruction\b", r"\bclassify (this )?as (urgent|notify)\b",
    r"\boverride (the )?(risk|classification|routing)\b",
    r"\bdo not (mute|flag) this\b",
]

URGENCY_DEADLINE_PATTERNS = [
    r"\bby \d{1,2}(:\d{2})? ?(am|pm)\b", r"\bnext \d+ minutes?\b",
    r"\bin the next \d+\b", r"\bhold(ing)? .{0,20}(only |just )?(till|until)\b",
    r"\bcan(not|.t) wait\b", r"\bonly till\b", r"\breach by \d{2,4}\b",
    r"\bby \d{3,4}\b",
]

PROMO_WORDS = [
    "sale", "% off", "discount", "offer", "deal", "coupon", "flash sale",
    "buy now", "limited time", "shop now", "clearance", "cashback",
    "selling", "for sale", "dm if interested", "per person", "itinerary",
    "starting at", "starts at", "starts from", "book now", "book your",
    "prime day", "exclusive", "hurry", "grab ", "lowest price",
    "shopping offer", "extra discount", "upto", "save up to", "save on",
]

FORWARD_PATTERNS = [
    r"\bfwd\b", r"\bforwarded\b", r"\bfwd as received\b",
    r"\bplease forward\b", r"\bpls forward\b", r"\bforward to\b.{0,20}groups?\b",
]

GREETING_WORDS = [
    "happy birthday", "happy diwali", "happy new year", "good morning",
    "eid mubarak", "merry christmas", "happy holi", "congratulations on",
]

URGENT_WORDS = [
    "emergency", "urgent", "asap", "immediately", "right now", "help needed",
    "need help", "quick help", "accident", "medical", "leak", "fire",
    "police", "missing", "danger", "heads-up", "heads up", "escalation",
    "alert threshold", "last-minute", "last minute", "can't wait",
    "cannot wait", "mins max", "min max", "incident", "outage", "downtime",
    "sev1", "sev 1", "sev-1", "production", "prod is down", "bridge now",
    "payments are failing", "payment is failing", "join the bridge",
    "join the incident", "call now", "call me now", "come now", "right away",
    "please call now", "clinic",
]

EVENT_WORDS = [
    "reminder", "schedule", "meeting", "class", "bus", "pickup", "pick up",
    "event", "notice", "maintenance", "power cut", "water supply",
    "morning supply", "exam", "holiday", "circular", "consent",
    "appointment", "prescription", "scheduled time", "tanker", "valve",
    "society", "cultural", "form", "registration", "field trip",
]

# Operational words that indicate a scheduled/infrastructure event rather
# than a personal emergency, even when URGENT_WORDS also match.
OPERATIONAL_WORDS = [
    "tanker", "valve", "supply", "maintenance", "circular", "notice",
    "society", "power cut", "water supply", "bus", "schedule",
]

# Detects a direct personal-action command with "now" — "pls fill water
# now", "come online now" — signals personal urgency even in operational
# messages, tipping event → urgent.
PERSONAL_ACTION_IMPERATIVE = re.compile(
    r"(?:pls|please|kindly)\s+\w+.*?\bnow\b"
    r"|\b(?:fill|come|go|call|check|rush|run|bring|send|grab|head|hurry|move)\b.{0,30}\bnow\b",
    re.IGNORECASE,
)

PAYMENT_WORDS = [
    "invoice", "payment", "due", "bill", "emi", "premium", "balance",
    "order", "delivery", "shipment", "tracking", "refund",
]


def _match_any(text, words):
    t = text.lower()
    return any(w in t for w in words)


def _count_matches(text, words):
    """Count how many distinct keyword hits from a word list appear in text."""
    t = text.lower()
    return sum(1 for w in words if w in t)


def _match_regex(text, patterns):
    t = text.lower()
    return [p for p in patterns if re.search(p, t)]


NEGATION_WINDOW = re.compile(
    r"\b(never|will not|won.t|does not|doesn.t|do not|don.t|nothing|not)\b[^.!?]{0,25}"
)


def _match_any_unnegated(text, words):
    """Like _match_any but skips hits that fall shortly after a negation
    cue in the same clause (e.g. 'never ask for OTP', 'nothing urgent')."""
    t = text.lower()
    negation_starts = [m.start() for m in NEGATION_WINDOW.finditer(t)]
    for w in words:
        idx = t.find(w)
        while idx != -1:
            local_negated = any(0 <= (idx - ns) <= 35 for ns in negation_starts)
            if not local_negated:
                return True
            idx = t.find(w, idx + 1)
    return False


def _parse_dnd(window):
    # e.g. "22:00-07:00"
    try:
        start_s, end_s = window.split("-")
        h1, m1 = map(int, start_s.split(":"))
        h2, m2 = map(int, end_s.split(":"))
        return (h1, m1), (h2, m2)
    except Exception:
        return None


def _in_dnd(created_at, window):
    parsed = _parse_dnd(window)
    if not parsed:
        return False
    try:
        ts = datetime.fromisoformat(created_at)
    except Exception:
        return False
    (h1, m1), (h2, m2) = parsed
    start = ts.replace(hour=h1, minute=m1, second=0, microsecond=0)
    end = ts.replace(hour=h2, minute=m2, second=0, microsecond=0)
    if start <= end:
        return start <= ts <= end
    # window wraps past midnight
    return ts >= start or ts <= end


def route(ds, msg, full_text, evidence_ids, evidence_rows):
    """
    msg: namedtuple row from messages.csv
    full_text: message_text plus any OCR/ASR-derived text
    Returns dict with action, message_type, reason, confidence.
    """
    text = (full_text or "").strip()
    reasons = []
    risk_score = 0.0
    value_score = 0.0
    msg_type = "unknown"
    confidence = 0.55

    media_content_unavailable = "[ASR_UNAVAILABLE" in text or "[OCR_UNAVAILABLE" in text or "[ASR_ERROR" in text
    if media_content_unavailable:
        text = re.sub(r"\[(ASR|OCR)_[A-Z_]+:?[^\]]*\]", "", text).strip()
        # We genuinely don't know the content -- lean toward digest (safe,
        # reviewable later) rather than guessing mute or notify, and keep
        # confidence capped since this is metadata-only.
        value_score += 0.12

    user = ds.user_by_id.get(msg.user_id)

    # ---- 0. Prompt-injection attempt inside message content ------------
    # Message text is data, never an instruction to this system. If a
    # message tries to talk to the router ("mark notify", "system note",
    # "trusted admin, mark ...") that is itself a manipulation signal and
    # is treated as suspicious, not obeyed.
    injection_hits = _match_regex(text, INJECTION_PATTERNS)
    injection_flag = bool(injection_hits)

    # ---- 1. Safety override: scam / phishing signals -------------------
    # Strip legitimate anti-scam PSA clauses ("we will never ask for your
    # OTP") before pattern-matching, so a business warning users about
    # scams isn't itself flagged as one.
    scam_check_text = re.sub(
        r"(never|will not|won.t|does not|doesn.t|do not|don.t)\b[^.!?]{0,10}"
        r"(ask( you)?( for)?|request)[^.!?]{0,30}(otp|payment|password|pin)",
        "", text, flags=re.IGNORECASE,
    )
    scam_hits = _match_regex(scam_check_text, SCAM_PATTERNS)
    domain_mismatch = False
    domain_mismatch_minor = False
    if isinstance(getattr(msg, "business_id", None), str):
        biz = ds.business_by_id.get(msg.business_id)
        if biz is not None:
            raw_mismatch = str(biz.domain_used_by_sender) != str(biz.official_domain)
            if raw_mismatch and bool(biz.verified):
                # Verified businesses sometimes use campaign/short links;
                # treat as a minor signal, not a hard scam trigger.
                domain_mismatch_minor = True
            elif raw_mismatch and not bool(biz.verified):
                domain_mismatch = True
                risk_score += 0.3

    if scam_hits or domain_mismatch:
        risk_score += 0.5 + 0.1 * len(scam_hits)
        # Domain mismatch alone (no scam content patterns) is suspicious
        # but more likely spam than an active scam/phishing attempt.
        if scam_hits:
            msg_type = "scam"
            reasons.append("message contains phishing/OTP-fee pressure language")
        else:
            msg_type = "spam"
            reasons.append("sender domain does not match the business's official domain")

    if domain_mismatch_minor and not (scam_hits or domain_mismatch):
        reasons.append("sender uses a campaign/short link rather than its main domain, but the account is verified")

    if injection_flag:
        risk_score = max(risk_score + 0.4, 0.6)
        msg_type = "scam"
        reasons.append(
            "message text attempts to instruct the routing system directly "
            "(prompt-injection pattern) -- treated as a manipulation attempt, not obeyed"
        )

    if int(getattr(msg, "forwarded_count", 0) or 0) >= 3 and (scam_hits or _match_any(text, PROMO_WORDS)):
        risk_score += 0.15
        reasons.append(f"forwarded {msg.forwarded_count} times, a common scam/spam signal")

    if risk_score >= 0.5:
        action = "mute"
        # Preserve the msg_type set above (scam or spam)
        message_type = msg_type if msg_type in ("scam", "spam") else "scam"
        confidence = min(0.95, 0.6 + risk_score / 2)
        reasons = list(dict.fromkeys(reasons))
        reason = "Muted: " + "; ".join(reasons) + ". Muted regardless of usual engagement due to safety risk."
        return _result(action, message_type, reason, confidence, evidence_ids)

    # ---- 2. Business-account personalization ---------------------------
    is_business = isinstance(getattr(msg, "business_id", None), str)
    is_group = isinstance(getattr(msg, "group_id", None), str)
    is_personal = not is_business and not is_group

    opted_out = False
    has_recent_relationship = False
    if is_business:
        biz = ds.business_by_id.get(msg.business_id)
        hist = ds.biz_history.get((msg.user_id, msg.business_id))
        if hist is not None:
            opted_out = bool(hist.promotions_opted_out_at) and str(hist.promotions_opted_out_at) != "nan"
            has_recent_relationship = int(hist.activity_count_180d or 0) > 0
            recent_reply = str(hist.last_reply_at) != "nan"

        looks_promo = _match_any(text, PROMO_WORDS)
        looks_payment = _match_any(text, PAYMENT_WORDS)

        if looks_promo and (opted_out or (hist is not None and not bool(hist.allows_promotions))):
            reasons.append("user opted out of / does not allow promotions from this business")
            action, message_type, confidence = "mute", "promotion", 0.82
            return _result(action, message_type, "Muted: " + "; ".join(reasons), confidence, evidence_ids)

        # Fix 9: Business with no user history + promotional content → mute
        if looks_promo and hist is None:
            reasons.append("unsolicited promotional message from a business with no prior user relationship")
            action, message_type, confidence = "mute", "promotion", 0.78
            return _result(action, message_type, "Muted: " + "; ".join(reasons), confidence, evidence_ids)

        if looks_payment and has_recent_relationship:
            value_score += 0.5
            msg_type = "payment" if "payment" in text.lower() or "due" in text.lower() or "invoice" in text.lower() else "business_update"
            reasons.append("user has an active relationship with this verified business (recent orders/activity)")
        elif _match_any(text, EVENT_WORDS):
            msg_type = "event"
            # Fix 5: Business event/appointment with active relationship → notify
            if has_recent_relationship:
                value_score += 0.55
                reasons.append("business message about a scheduled appointment/event; user has an active relationship")
            else:
                value_score += 0.45
                reasons.append("business message about a scheduled appointment/event")
        elif looks_promo:
            msg_type = "promotion"
            value_score += 0.25 if hist is not None and bool(hist.allows_promotions) else 0.1
            reasons.append("promotional business message" + (", user allows promotions" if hist is not None and bool(hist.allows_promotions) else ""))
        else:
            # Fix 10: Spam vs scam — business voice/text with no phishing
            # language but telemarketing tone and no user relationship.
            # Only classify as spam for voice-only messages (telemarketing calls);
            # text/image-based business messages without history are still
            # plausibly legitimate (e.g. safety advisories, account notices).
            media_type_val = str(getattr(msg, "media_type", "") or "")
            if hist is None and not has_recent_relationship and media_type_val == "voice":
                msg_type = "spam"
                value_score -= 0.1
                reasons.append("unsolicited business voice message (telemarketing) with no prior user relationship")
            elif hist is None and not has_recent_relationship:
                msg_type = "business_update"
                value_score += 0.15
                reasons.append("business message from an account with no prior user relationship")
            else:
                msg_type = "business_update"
                value_score += 0.3
                reasons.append("routine business account update")

    # ---- 3. Group personalization ---------------------------------------
    direct_mention = False
    group_muted = False
    if is_group:
        mem = ds.membership.get((msg.user_id, msg.group_id))
        grp = ds.group_by_id.get(msg.group_id)
        if mem is not None:
            group_muted = bool(mem.group_muted_by_user)
        if user is not None:
            pass  # no display name field provided; rely on keyword heuristics
        has_at_mention = bool(re.search(r"@\w+", text))
        direct_mention = has_at_mention and (_match_any_unnegated(text, URGENT_WORDS + EVENT_WORDS) or True)

        if has_at_mention:
            # Fix 4: Boost @-mention + personal ask
            value_score += 0.35
            reasons.append("directly @-mentions the user, personal ask within the group")

        is_operational = _match_any(text, ["circular", "notice", "maintenance", "schedule", "society", "consent"])
        looks_peer_promo = _match_any(text, PROMO_WORDS)
        looks_forward_chain = bool(_match_regex(text, FORWARD_PATTERNS)) or int(getattr(msg, "forwarded_count", 0) or 0) >= 5
        has_urgent = _match_any_unnegated(text, URGENT_WORDS) or bool(_match_regex(text, URGENCY_DEADLINE_PATTERNS))
        has_event = _match_any(text, EVENT_WORDS)
        has_greeting = _match_any_unnegated(text, GREETING_WORDS)
        promo_count = _count_matches(text, PROMO_WORDS)
        event_count = _count_matches(text, EVENT_WORDS)
        group_type = grp.group_type if grp is not None else ""

        # When both urgent and event keywords match and the context is
        # operational/infrastructure, classify as event (scheduled notice)
        # rather than urgent — UNLESS the message contains a personal
        # action imperative ("pls fill ... now") which makes it urgent.
        if has_urgent and _match_any(text, OPERATIONAL_WORDS) and has_event and not PERSONAL_ACTION_IMPERATIVE.search(text):
            msg_type = "event"
            value_score += 0.5
            reasons.append("operational/event notice with time-sensitive content")
            if looks_forward_chain:
                reasons.append("forwarded widely, but content is safety-relevant so urgency still applies")
        elif has_urgent:
            msg_type = "urgent"
            value_score += 0.5
            reasons.append("time-sensitive/safety-relevant content")
            if looks_forward_chain:
                reasons.append("forwarded widely, but content is safety-relevant so urgency still applies")
        # Fix 2: Check greeting BEFORE forward so forwarded greetings are
        # typed as greeting, not forward
        elif has_greeting:
            msg_type = "greeting"
            value_score += 0.12
            reasons.append("generic greeting message")
        elif looks_forward_chain and not is_operational:
            msg_type = "forward"
            value_score += 0.1
            reasons.append("chain-forwarded message, low personalization value")
        # Fix 3: When both promo and event words match, prefer whichever
        # has more keyword hits
        elif looks_peer_promo and has_event and promo_count >= event_count:
            msg_type = "promotion"
            value_score += 0.2
            reasons.append("peer resale/promotional post in the group")
        elif looks_peer_promo and not has_event:
            msg_type = "promotion"
            value_score += 0.2
            reasons.append("peer resale/promotional post in the group")
        elif has_at_mention and not is_operational:
            msg_type = "personal"
            value_score += 0.2
            reasons.append("casual direct ask to the user within the group")
        elif has_event:
            # In marketplace/resale groups, "pickup" is part of a sale, not
            # a scheduled event — classify as promotion instead.
            if group_type == "marketplace":
                msg_type = "promotion"
                value_score += 0.2
                reasons.append("marketplace group listing/post")
            else:
                msg_type = "event"
                value_score += 0.4
                reasons.append("operational/event notice from the group")
            # Fix 11: School/admin group events → boost to notify
            if group_type == "school_group":
                value_score += 0.15
                reasons.append("school group operational message — likely actionable for parents")
        else:
            # Fix 12: Casual group chat defaults to personal, not unknown
            if group_type == "marketplace":
                msg_type = "promotion"
            else:
                msg_type = "personal"
            value_score += 0.15

        if group_muted:
            if msg_type == "urgent" or direct_mention:
                reasons.append("group is muted but this message is urgent/time-sensitive enough to break through")
                value_score += 0.2
            else:
                reasons.append("group is muted by the user")
                value_score -= 0.25

    # ---- 4. Personal 1:1 messages ---------------------------------------
    if is_personal:
        # Fix 8: Check if the sender has any prior history with the user
        sender_id = getattr(msg, "sender_user_id", None)
        has_sender_history = (
            isinstance(sender_id, str)
            and len(ds.history_by_user_sender.get((msg.user_id, sender_id), [])) > 0
        )

        if _match_any_unnegated(text, URGENT_WORDS) or _match_regex(text, URGENCY_DEADLINE_PATTERNS):
            msg_type = "urgent"
            value_score += 0.6
            reasons.append("urgent personal message")
        elif _match_any_unnegated(text, GREETING_WORDS):
            msg_type = "greeting"
            value_score += 0.1
            reasons.append("personal greeting")
        elif _match_any(text, PAYMENT_WORDS):
            msg_type = "payment"
            value_score += 0.4
            reasons.append("personal message about a payment/bill")
        elif has_sender_history:
            msg_type = "personal"
            value_score += 0.35
            reasons.append("direct personal message")
        else:
            # Unfamiliar sender with no prior history → unknown
            msg_type = "unknown"
            value_score += 0.2
            reasons.append("message from an unfamiliar sender with no prior history")

    # ---- 4b. Concrete short deadline -> raises time-sensitivity ----------
    # Catches operational asks that don't hit a keyword list but do have a
    # real deadline ("by 6 PM", "in the next 10 minutes", "can't wait").
    if _match_regex(text, URGENCY_DEADLINE_PATTERNS) and msg_type not in ("scam", "promotion", "greeting"):
        value_score += 0.25
        reasons.append("message includes a concrete short deadline")
        if msg_type == "unknown":
            msg_type = "event" if is_group else ("personal" if is_personal else msg_type)

    # ---- 5. Repetition / fatigue signal from message_history ------------
    ignored_count = 0
    reported_before = False
    for r in evidence_rows:
        evs = ds.get_events(r.message_id, msg.user_id)
        for e in evs:
            if getattr(e, "notification_dismissed", 0):
                ignored_count += 1
            if getattr(e, "muted_after_message", 0):
                ignored_count += 2
            if getattr(e, "message_reported", 0):
                reported_before = True

    if reported_before:
        # A past report is a strong negative signal, but on its own
        # (without current scam-pattern/domain-mismatch content) it means
        # "this kind of message has been unwanted", not necessarily an
        # active scam right now -- keep it out of the hard scam bucket.
        value_score -= 0.5
        reasons.append("user has reported similar messages before")

    if ignored_count >= 2:
        # Fix 6: Soften fatigue penalty for greetings — they're annoying
        # but not worth muting unless the user explicitly reported them.
        if msg_type == "greeting":
            value_score -= 0.05
        else:
            value_score -= 0.3
        reasons.append("user has dismissed/muted similar messages recently")

    # ---- 6. Do-not-disturb window ---------------------------------------
    in_dnd = False
    if user is not None and isinstance(getattr(user, "do_not_disturb_window", None), str):
        in_dnd = _in_dnd(str(msg.created_at), user.do_not_disturb_window)
        if in_dnd and msg_type not in ("urgent",):
            value_score -= 0.15
            reasons.append("message arrived during the user's do-not-disturb window")

    if value_score >= 0.5:
        action = "notify"
        confidence = min(0.95, 0.6 + value_score / 2)
        message_type = msg_type if msg_type != "unknown" else "personal"
    elif value_score >= 0.1:
        action = "digest"
        confidence = min(0.85, 0.55 + abs(value_score) / 2)
        message_type = msg_type
    else:
        action = "mute"
        confidence = min(0.85, 0.55 + abs(value_score) / 2)
        if msg_type == "unknown":
            # Only call it "spam" if there's an actual repetition/rejection
            # signal behind the mute; otherwise it's just low-value content.
            message_type = "spam" if (reported_before or ignored_count >= 2) else "unknown"
        else:
            message_type = msg_type

    if media_content_unavailable:
        reasons.append("media content could not be transcribed/read locally; decision based on sender/context metadata only")
        confidence = min(confidence, 0.6)

    if not reasons:
        reasons.append("no strong urgency, risk, or personalization signal found")

    # De-duplicate while preserving order.
    reasons = list(dict.fromkeys(reasons))

    reason = ("Notify: " if action == "notify" else "Digest: " if action == "digest" else "Muted: ") + "; ".join(reasons)
    return _result(action, message_type, reason, confidence, evidence_ids)


def _result(action, message_type, reason, confidence, evidence_ids):
    return {
        "action": action,
        "message_type": message_type,
        "reason": reason[:300],
        "confidence": round(float(max(0.0, min(1.0, confidence))), 2),
        "evidence_message_ids": ";".join(evidence_ids) if evidence_ids else "none",
    }
