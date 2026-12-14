"""Deterministic per-kind fallback message composer grounded in Situation & FactAllowlist."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
import re
from typing import Any, Literal

from vera.llm import LLMClient, get_default_llm_client
from vera.prompts import build_composer_prompt
from vera.situation import Situation
from vera.validate import validate_message

CtaType = Literal["open_ended", "binary_yes_no", "multi_choice_slot", "none"]


@dataclass(frozen=True)
class ComposedMessage:
    """Composed outbound message ready for validation and delivery."""

    body: str
    template_params: list[str]
    cta: CtaType
    send_as: Literal["vera", "merchant_on_behalf"]
    suppression_key: str
    rationale: str


def _hinglish_ask(cta: CtaType, english_ask: str, hinglish_ask: str, sit: Situation) -> str:
    """Return Hinglish-adapted or English ask based on recipient language preference."""
    if sit.use_hinglish:
        return hinglish_ask
    return english_ask


def _format_4_lines(name_line: str, why_now: str, shop_line: str, ask_line: str) -> str:
    """Assemble the 4-line message shape cleanly."""
    parts = [p.strip() for p in (name_line, why_now, shop_line, ask_line) if p and p.strip()]
    return "\n".join(parts)


def _compose_customer_message(
    sit: Situation,
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any],
    cta: CtaType,
) -> tuple[str, list[str], CtaType]:
    """Compose customer-facing message (send_as='merchant_on_behalf') from allowlisted facts."""
    kind = str(trigger.get("kind") or "")
    payload = trigger.get("payload") or {}
    rel = customer.get("relationship") or {}
    prefs = customer.get("preferences") or {}
    cust_name = sit.customer_name or "there"
    name_line = sit.salutation

    if kind == "recall_due":
        due_date = str(payload.get("due_date") or "")
        last_date = str(payload.get("last_service_date") or rel.get("last_visit") or "")
        service = str(payload.get("service_due") or "routine check").replace("_", " ")
        slots = payload.get("available_slots") or []
        offer_bit = f" ({sit.active_offer})" if sit.active_offer else ""

        if sit.use_hinglish:
            why_now = (
                f"Aapki last visit {last_date} ko thi — ab {service} recall due hai ({due_date})."
                if last_date and due_date
                else f"Aapka {service} recall ab due hai."
            )
        else:
            why_now = (
                f"Your last visit was {last_date} — your {service} recall is due around {due_date}."
                if last_date and due_date
                else f"Your {service} recall is due."
            )

        if len(slots) >= 2:
            s1 = slots[0].get("label", "")
            s2 = slots[1].get("label", "")
            if sit.use_hinglish:
                shop_line = f"Aapke liye 2 slots ready hain{offer_bit}: {s1} ya {s2}."
                ask_line = "Reply 1 for first slot, 2 for second, ya apna preferred time bataiye."
            else:
                shop_line = f"We have 2 slots open{offer_bit}: {s1} or {s2}."
                ask_line = "Reply 1 for first slot, 2 for second, or tell us a time that works."
            return _format_4_lines(name_line, why_now, shop_line, ask_line), [
                cust_name, sit.business_name, why_now, shop_line, ask_line
            ], "multi_choice_slot"

        shop_line = (
            f"We currently have {sit.active_offer} available at {sit.locality}."
            if sit.active_offer
            else f"We have weekday slots open at {sit.locality}."
        )
        ask_line = _hinglish_ask(
            cta,
            "Reply YES if you'd like me to hold a slot, or STOP to opt out.",
            "Slot book karne ke liye YES reply karein, ya STOP bhejein.",
            sit,
        )
        return _format_4_lines(name_line, why_now, shop_line, ask_line), [
            cust_name, sit.business_name, why_now, shop_line, ask_line
        ], "binary_yes_no"

    if kind == "chronic_refill_due":
        molecules = payload.get("molecule_list") or []
        meds_str = ", ".join(str(m) for m in molecules) if molecules else "monthly medicines"
        runs_out = str(payload.get("stock_runs_out_iso") or "")[:10]
        if sit.use_hinglish:
            why_now = (
                f"{cust_name} ji ki regular medicines ({meds_str}) {runs_out} ko khatam hongi."
                if runs_out
                else f"{cust_name} ji ki regular medicines ({meds_str}) ka refill due hai."
            )
            offer_txt = f" Active offer: {sit.active_offer}." if sit.active_offer else ""
            shop_line = f"Same dose pack {sit.locality} store pe ready hai.{offer_txt}"
            ask_line = "Dispatch ke liye YES reply karein, ya STOP agar abhi nahi chahiye."
        else:
            why_now = (
                f"Your regular medicines ({meds_str}) run out on {runs_out}."
                if runs_out
                else f"Your regular medicines ({meds_str}) are due for refill."
            )
            offer_txt = f" Active offer: {sit.active_offer}." if sit.active_offer else ""
            shop_line = f"Same pack is ready at our {sit.locality} store.{offer_txt}"
            ask_line = "Reply YES to dispatch, or STOP to skip."
        return _format_4_lines(name_line, why_now, shop_line, ask_line), [
            cust_name, sit.business_name, meds_str, runs_out or "soon", ask_line
        ], "binary_yes_no"

    if kind == "wedding_package_followup":
        wedding_date = str(payload.get("wedding_date") or prefs.get("wedding_date") or "")
        days_left = payload.get("days_to_wedding")
        trial_date = str(payload.get("trial_completed") or rel.get("last_visit") or "")
        why_now = (
            f"{days_left} days to your wedding ({wedding_date}) after your {trial_date} bridal trial — prep window is open."
            if days_left is not None and wedding_date
            else f"Following up on your bridal trial ({trial_date}) at {sit.business_name}."
        )
        pref_slot = str(prefs.get("preferred_slots") or "weekend").replace("_", " ")
        shop_line = (
            f"We can align with your {pref_slot} preference and {sit.active_offer}."
            if sit.active_offer
            else f"We have {pref_slot} slots open at {sit.locality}."
        )
        ask_line = _hinglish_ask(
            cta,
            "Reply YES to block a session slot, or STOP to skip.",
            "Session slot block karne ke liye YES reply karein, ya STOP bhejein.",
            sit,
        )
        return _format_4_lines(name_line, why_now, shop_line, ask_line), [
            cust_name, sit.business_name, why_now, shop_line, ask_line
        ], "binary_yes_no"

    if kind == "trial_followup":
        trial_date = str(payload.get("trial_date") or rel.get("last_visit") or "")
        options = payload.get("next_session_options") or []
        slot_label = options[0].get("label") if options and isinstance(options[0], dict) else ""
        if sit.use_hinglish:
            why_now = f"{trial_date} ke trial session ke baad next session ka schedule ready hai."
            shop_line = (
                f"Agla option: {slot_label} ({sit.locality})."
                if slot_label
                else f"Aapke liye {sit.locality} studio mein slots open hain."
            )
            ask_line = "Slot confirm karne ke liye YES reply karein, ya apna time batayein."
        else:
            why_now = f"Following up after the trial session on {trial_date}."
            shop_line = (
                f"Next option open at {sit.locality}: {slot_label}."
                if slot_label
                else f"We have trial continuation slots open at {sit.locality}."
            )
            ask_line = "Reply YES to reserve a spot, or STOP if not now."
        return _format_4_lines(name_line, why_now, shop_line, ask_line), [
            cust_name, sit.business_name, why_now, shop_line, ask_line
        ], "binary_yes_no"

    if kind == "appointment_tomorrow":
        slot_str = str(payload.get("slot_label") or prefs.get("preferred_slots") or "tomorrow").replace("_", " ")
        why_now = f"Reminder for your upcoming appointment ({slot_str}) at {sit.business_name}, {sit.locality}."
        shop_line = (
            f"Your previous visits ({rel.get('visits_total', 1)}) are on file so check-in stays quick."
            if rel.get("visits_total") is not None
            else f"Our team at {sit.locality} is ready for you."
        )
        ask_line = _hinglish_ask(
            cta,
            "Reply YES to confirm your visit, or STOP to reschedule.",
            "Visit confirm karne ke liye YES reply karein, ya reschedule ke liye time batayein.",
            sit,
        )
        return _format_4_lines(name_line, why_now, shop_line, ask_line), [
            cust_name, sit.business_name, slot_str, ask_line
        ], "binary_yes_no"

    # customer_lapsed_soft / customer_lapsed_hard
    days_since = payload.get("days_since_last_visit")
    focus = str(payload.get("previous_focus") or prefs.get("training_focus") or "").replace("_", " ")
    last_visit = str(rel.get("last_visit") or "")
    if sit.use_hinglish:
        why_now = (
            f"Aapki last visit ko {days_since} din ho gaye hain — no pressure, bas ek quick check-in."
            if days_since is not None
            else f"Aapki last visit ({last_visit}) ke baad kaafi time ho gaya — quick check-in."
        )
    else:
        why_now = (
            f"It's been {days_since} days since your last visit — no judgment, just checking in."
            if days_since is not None
            else f"It's been a while since your {last_visit} visit — just checking in."
        )
    focus_note = f" aligned with your {focus} goal" if focus else ""
    shop_line = (
        f"We have {sit.active_offer}{focus_note} at {sit.locality}."
        if sit.active_offer
        else f"We have fresh evening/weekend slots{focus_note} at {sit.locality}."
    )
    ask_line = _hinglish_ask(
        cta,
        "Reply YES if you want me to hold a spot, or STOP to opt out.",
        "Spot hold karne ke liye YES reply karein, ya STOP bhejein.",
        sit,
    )
    return _format_4_lines(name_line, why_now, shop_line, ask_line), [
        cust_name, sit.business_name, why_now, shop_line, ask_line
    ], "binary_yes_no"


def _compose_merchant_message(
    sit: Situation,
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    cta: CtaType,
) -> tuple[str, list[str], CtaType]:
    """Compose merchant-facing message (send_as='vera') from allowlisted facts."""
    kind = str(trigger.get("kind") or "")
    payload = trigger.get("payload") or {}
    perf = merchant.get("performance") or {}
    peer = category.get("peer_stats") or {}
    agg = merchant.get("customer_aggregate") or {}
    name_line = f"{sit.salutation},"
    digest = sit.digest_item

    if kind in {"research_digest", "research_digest_release"} and digest is not None:
        title = str(digest.get("title") or "")
        source = str(digest.get("source") or "")
        trial_n = digest.get("trial_n")
        trial_txt = f" ({trial_n}-patient trial)" if trial_n is not None else ""
        why_now = (
            f"New {sit.category_slug} digest{trial_txt}: {title} — {source}."
            if source
            else f"New {sit.category_slug} digest{trial_txt}: {title}."
        )
        ask_line = _hinglish_ask(
            cta,
            "Want me to pull the summary and draft a patient WhatsApp you can share?",
            "Kya main iska short summary aur patient WhatsApp draft bhejun?",
            sit,
        )
        return _format_4_lines(name_line, why_now, sit.shop_fact, ask_line), [
            sit.salutation, title, sit.shop_fact, ask_line
        ], "open_ended"

    if kind == "regulation_change" and digest is not None:
        title = str(digest.get("title") or "")
        source = str(digest.get("source") or "")
        summary = str(digest.get("summary") or "")
        why_now = f"Compliance update ({source}): {title}. {summary}".strip()
        ask_line = _hinglish_ask(
            cta,
            "Reply YES if you want a quick compliance checklist for your clinic, or STOP to skip.",
            "Clinic ke liye quick checklist chahiye toh YES reply karein, ya STOP bhejein.",
            sit,
        )
        return _format_4_lines(name_line, why_now, sit.shop_fact, ask_line), [
            sit.salutation, title, sit.shop_fact, ask_line
        ], "binary_yes_no"

    if kind == "supply_alert" and digest is not None:
        molecule = str(payload.get("molecule") or "")
        batches = payload.get("affected_batches") or []
        mfr = str(payload.get("manufacturer") or "")
        source = str(digest.get("source") or "")
        batch_str = ", ".join(str(b) for b in batches)
        why_now = (
            f"Urgent {source}: voluntary recall on {molecule} batches ({batch_str}) by {mfr} — sub-potency alert."
            if batch_str
            else f"Urgent {source}: {digest.get('title', 'supply alert')}."
        )
        ask_line = _hinglish_ask(
            cta,
            "Reply YES to draft the patient WhatsApp notice and replacement workflow, or STOP to skip.",
            "Affected patients ke liye WhatsApp notice draft karun? YES ya STOP reply karein.",
            sit,
        )
        return _format_4_lines(name_line, why_now, sit.shop_fact, ask_line), [
            sit.salutation, why_now, sit.shop_fact, ask_line
        ], "binary_yes_no"

    if kind == "cde_opportunity" and digest is not None:
        title = str(digest.get("title") or "")
        source = str(digest.get("source") or "")
        credits = payload.get("credits") or digest.get("credits")
        credit_txt = f" ({credits} CDE credits)" if credits is not None else ""
        why_now = f"Upcoming CDE session{credit_txt}: {title} — {source}."
        ask_line = _hinglish_ask(
            cta,
            "Want me to share the session details?",
            "Kya main is session ki details bhejun?",
            sit,
        )
        return _format_4_lines(name_line, why_now, sit.shop_fact, ask_line), [
            sit.salutation, title, sit.shop_fact, ask_line
        ], "open_ended"

    if kind == "renewal_due":
        days = payload.get("days_remaining")
        if days is None:
            days = (merchant.get("subscription") or {}).get("days_remaining")
        plan = payload.get("plan") or (merchant.get("subscription") or {}).get("plan") or "Pro"
        amt = payload.get("renewal_amount")
        amt_txt = f" (₹{amt})" if amt is not None else ""
        if sit.use_hinglish:
            why_now = (
                f"Aapka {plan} plan{amt_txt} {days} dino mein expire ho raha hai."
                if days is not None
                else f"Aapka {plan} plan renewal due hai{amt_txt}."
            )
            ask_line = "Renewal link aur summary bhejun? YES ya STOP reply karein."
        else:
            why_now = (
                f"Your {plan} subscription{amt_txt} has {days} days remaining."
                if days is not None
                else f"Your {plan} subscription renewal is due{amt_txt}."
            )
            ask_line = "Reply YES to review renewal options, or STOP to skip."
        return _format_4_lines(name_line, why_now, sit.shop_fact, ask_line), [
            sit.salutation, why_now, sit.shop_fact, ask_line
        ], "binary_yes_no"

    if kind in {"perf_dip", "seasonal_perf_dip"}:
        metric = str(payload.get("metric") or "views")
        delta = payload.get("delta_pct")
        if delta is None:
            delta = (perf.get("delta_7d") or {}).get(f"{metric}_pct")
        window = payload.get("window")
        is_seasonal = bool(payload.get("is_expected_seasonal"))
        pct_str = f"{round(abs(float(delta)) * 100):.0f}%" if delta is not None else ""
        if is_seasonal:
            win_txt = f" ({window})" if window else ""
            why_now = (
                f"Your {metric} dipped {pct_str}{win_txt}, which matches the expected Apr-Jun seasonal lull across metro gyms."
                if pct_str
                else f"Your {metric} reflects the expected Apr-Jun seasonal lull."
            )
            ask_line = "Want me to draft a member retention challenge to keep existing signups active?"
            return _format_4_lines(name_line, why_now, sit.shop_fact, ask_line), [
                sit.salutation, why_now, sit.shop_fact, ask_line
            ], "open_ended"

        if sit.use_hinglish:
            win_hi = f"Pichle {window} mein " if window else ""
            why_now = (
                f"{win_hi}aapke {metric} {pct_str} down hue hain."
                if pct_str
                else f"{win_hi}aapke {metric} mein dip dikha hai."
            )
            ask_line = "Kya main isko fix karne ke liye ek quick GBP action plan bhejun?"
        else:
            win_en = f" over the last {window}" if window else ""
            why_now = (
                f"Your {metric} dropped {pct_str}{win_en}."
                if pct_str
                else f"Your {metric} dipped{win_en}."
            )
            ask_line = "Want me to share one quick fix to lift enquiries this week?"
        return _format_4_lines(name_line, why_now, sit.shop_fact, ask_line), [
            sit.salutation, why_now, sit.shop_fact, ask_line
        ], "open_ended"

    if kind == "perf_spike":
        metric = str(payload.get("metric") or "calls")
        delta = payload.get("delta_pct")
        if delta is None:
            delta = (perf.get("delta_7d") or {}).get(f"{metric}_pct")
        pct_str = f"+{round(abs(float(delta)) * 100):.0f}%" if delta is not None else "up"
        driver = payload.get("likely_driver")
        driver_txt = f" — likely driven by {str(driver).replace('_', ' ')}" if driver else ""
        win_txt = f" over {payload['window']}" if payload.get("window") else ""
        why_now = f"Your {metric} jumped {pct_str}{win_txt}{driver_txt}."
        ask_line = _hinglish_ask(
            cta,
            "Want me to double down with a matching GBP post this week?",
            "Kya main is trend pe ek matching GBP post draft karun?",
            sit,
        )
        return _format_4_lines(name_line, why_now, sit.shop_fact, ask_line), [
            sit.salutation, why_now, sit.shop_fact, ask_line
        ], "open_ended"

    if kind == "gbp_unverified":
        uplift = payload.get("estimated_uplift_pct")
        uplift_txt = f" (verified profiles see ~{round(float(uplift) * 100):.0f}% uplift)" if uplift is not None else ""
        if sit.use_hinglish:
            why_now = f"Aapki Google Business Profile abhi unverified hai{uplift_txt}."
            ask_line = "Verification start karne ke liye YES reply karein, ya STOP bhejein."
        else:
            why_now = f"Your Google Business Profile is currently unverified{uplift_txt}."
            ask_line = "Reply YES to start verification steps, or STOP to skip."
        return _format_4_lines(name_line, why_now, sit.shop_fact, ask_line), [
            sit.salutation, why_now, sit.shop_fact, ask_line
        ], "binary_yes_no"

    if kind == "active_planning_intent":
        topic = str(payload.get("intent_topic") or "your new plan").replace("_", " ")
        offer_bit = f" Building around '{sit.active_offer}' in {sit.locality}:" if sit.active_offer else f" Starter plan for {sit.business_name} ({sit.locality}):"
        step1 = "- First: lock the service + price and publish on your Google Business Profile."
        step2 = "- Next: send a short WhatsApp broadcast to your active roster."
        ask_line = _hinglish_ask(
            cta,
            "Reply YES to confirm and I'll prepare the draft copy now, or STOP to hold.",
            "Draft copy abhi ready karun? Confirm karne ke liye YES ya STOP reply karein.",
            sit,
        )
        body = f"{name_line}\nHere is the concrete next step for {topic}.{offer_bit}\n{step1}\n{step2}\n{ask_line}"
        return body, [sit.salutation, topic, sit.business_name, ask_line], "binary_yes_no"

    if kind == "competitor_opened":
        comp = str(payload.get("competitor_name") or "A nearby clinic")
        dist = payload.get("distance_km")
        their_offer = str(payload.get("their_offer") or "")
        dist_txt = f" ({dist} km away)" if dist is not None else f" near {sit.locality}"
        offer_txt = f" with '{their_offer}'" if their_offer else ""
        why_now = f"{comp} opened{dist_txt}{offer_txt}."
        ask_line = _hinglish_ask(
            cta,
            "Want me to draft a GBP post highlighting your advantage in this locality?",
            "Kya main aapki locality mein ek strong GBP post draft karun?",
            sit,
        )
        return _format_4_lines(name_line, why_now, sit.shop_fact, ask_line), [
            sit.salutation, why_now, sit.shop_fact, ask_line
        ], "open_ended"

    if kind == "review_theme_emerged":
        theme = str(payload.get("theme") or "customer feedback").replace("_", " ")
        occ = payload.get("occurrences_30d")
        occ_txt = f"{occ} recent reviews" if occ is not None else "Recent reviews"
        if sit.use_hinglish:
            why_now = f"{occ_txt} mein '{theme}' mention hua hai — customer feedback pe dhyan dena zaroori hai."
            ask_line = "Kya main in reviews ke liye polite reply drafts banaun?"
        else:
            why_now = f"{occ_txt} mention '{theme}' at {sit.business_name}."
            ask_line = "Want me to draft concise replies and a quick fix note for your profile?"
        return _format_4_lines(name_line, why_now, sit.shop_fact, ask_line), [
            sit.salutation, why_now, sit.shop_fact, ask_line
        ], "open_ended"

    if kind == "winback_eligible":
        days = payload.get("days_since_expiry")
        lapsed_new = payload.get("lapsed_customers_added_since_expiry")
        if sit.use_hinglish:
            why_now = (
                f"Plan expire hue {days} din ho gaye hain aur {lapsed_new} customers lapse hue hain."
                if days is not None and lapsed_new is not None
                else "Aapka profile maintenance pause hone ke baad enquiries kam hui hain."
            )
            ask_line = "Restart options dekhne ke liye YES reply karein, ya STOP bhejein."
        else:
            why_now = (
                f"It has been {days} days since plan expiry with {lapsed_new} newly lapsed customers."
                if days is not None and lapsed_new is not None
                else "Your profile visibility has dipped since plan expiry."
            )
            ask_line = "Reply YES to reactivate your profile plan, or STOP to opt out."
        return _format_4_lines(name_line, why_now, sit.shop_fact, ask_line), [
            sit.salutation, why_now, sit.shop_fact, ask_line
        ], "binary_yes_no"

    if kind == "ipl_match_today":
        match = str(payload.get("match") or "IPL match")
        venue = str(payload.get("venue") or sit.city)
        is_weeknight = payload.get("is_weeknight")
        # Check category digest for IPL cover insight
        ipl_note = ""
        for item in category.get("digest", []):
            if "ipl" in str(item.get("id", "")).lower():
                ipl_note = " Note: Saturday IPL matches shift orders home (-12% covers), so focus on delivery." if is_weeknight is False else ""
                break
        if sit.use_hinglish:
            why_now = f"Aaj {venue} mein {match} hai.{ipl_note}".strip()
            ask_line = "Kya main delivery-focused match-night post draft karun?"
        else:
            why_now = f"Heads-up: {match} is at {venue} today.{ipl_note}".strip()
            ask_line = "Want me to draft a delivery-focused match-night post?"
        return _format_4_lines(name_line, why_now, sit.shop_fact, ask_line), [
            sit.salutation, why_now, sit.shop_fact, ask_line
        ], "open_ended"

    if kind == "category_seasonal":
        trends = payload.get("trends") or []
        beats = category.get("seasonal_beats") or []
        if trends and isinstance(trends, list):
            trend_txt = ", ".join(str(t).replace("_", " ") for t in trends[:3])
            why_now = f"Summer demand shift in {sit.category_slug}: {trend_txt}."
        elif beats:
            why_now = f"Seasonal window ({beats[0].get('month_range', '')}): {beats[0].get('note', '')}."
        else:
            why_now = f"Seasonal demand is shifting for {sit.category_slug} in {sit.city}."
        ask_line = _hinglish_ask(
            cta,
            "Want me to draft a seasonal offer post for your store?",
            "Kya main aapke store ke liye ek seasonal offer post draft karun?",
            sit,
        )
        return _format_4_lines(name_line, why_now, sit.shop_fact, ask_line), [
            sit.salutation, why_now, sit.shop_fact, ask_line
        ], "open_ended"

    if kind == "festival_upcoming":
        fest = str(payload.get("festival") or "Upcoming festival")
        days = payload.get("days_until")
        date = str(payload.get("date") or "")
        why_now = (
            f"{fest} is on {date} ({days} days away) — good time to prep your seasonal listing."
            if days is not None and date
            else f"{fest} is coming up — good time to prep your seasonal listing."
        )
        ask_line = _hinglish_ask(
            cta,
            "Want me to prepare a festive GBP post for your business?",
            "Kya main festive GBP post ready karun?",
            sit,
        )
        return _format_4_lines(name_line, why_now, sit.shop_fact, ask_line), [
            sit.salutation, why_now, sit.shop_fact, ask_line
        ], "open_ended"

    if kind == "milestone_reached":
        metric = str(payload.get("metric") or "reviews").replace("_", " ")
        now_val = payload.get("value_now")
        target = payload.get("milestone_value")
        why_now = (
            f"You are at {now_val} {metric} — right next to the {target} milestone."
            if now_val is not None and target is not None
            else f"You hit a new {metric} milestone at {sit.business_name}."
        )
        ask_line = _hinglish_ask(
            cta,
            "Want me to draft a thank-you Google post to celebrate and invite more reviews?",
            "Kya main is milestone par ek thank-you Google post draft karun?",
            sit,
        )
        return _format_4_lines(name_line, why_now, sit.shop_fact, ask_line), [
            sit.salutation, why_now, sit.shop_fact, ask_line
        ], "open_ended"

    if kind == "curious_ask_due":
        if sit.use_hinglish:
            why_now = f"Is hafte main {sit.business_name} ke liye ek fresh Google post aur WhatsApp reply draft kar rahi hoon."
            ask_line = f"{sit.locality} mein abhi customers kaunsi service sabse zyada maang rahe hain?"
        else:
            why_now = f"I'm putting together a fresh Google post and quick WhatsApp reply for {sit.business_name} this week."
            ask_line = f"Which service is getting the most customer requests in {sit.locality}?"
        return _format_4_lines(name_line, why_now, sit.shop_fact, ask_line), [
            sit.salutation, why_now, sit.shop_fact, ask_line
        ], "open_ended"

    if kind == "dormant_with_vera":
        days = payload.get("days_since_last_merchant_message")
        why_now = (
            f"It has been {days} days since we last connected on {sit.business_name}."
            if days is not None
            else f"Checking back in on {sit.business_name}."
        )
        ask_line = _hinglish_ask(
            cta,
            "Want a quick snapshot of what changed on your Google profile this month?",
            "Kya main aapke Google profile ka ek quick update bhejun?",
            sit,
        )
        return _format_4_lines(name_line, why_now, sit.shop_fact, ask_line), [
            sit.salutation, why_now, sit.shop_fact, ask_line
        ], "open_ended"

    # Generic fallback strictly using allowlisted facts
    why_now = f"Update for {sit.business_name} in {sit.locality} regarding {kind.replace('_', ' ')}."
    ask_line = _hinglish_ask(
        cta,
        "Want me to prepare the next step for your profile?",
        "Kya main agla step ready karun?",
        sit,
    )
    return _format_4_lines(name_line, why_now, sit.shop_fact, ask_line), [
        sit.salutation, why_now, sit.shop_fact, ask_line
    ], cta


def _clean_llm_output(raw: str) -> str:
    """Strip surrounding code fences or outer quotes from model output."""
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    if len(text) >= 2 and (
        (text[0] == '"' and text[-1] == '"') or (text[0] == "'" and text[-1] == "'")
    ):
        text = text[1:-1].strip()
    return re.sub(r"\n{3,}", "\n\n", text)


def compose_message(
    sit: Situation,
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None,
    cta: CtaType,
    objective: str,
    rationale: str,
    llm_client: LLMClient | None = None,
    use_env_llm: bool = True,
    llm_timeout_seconds: float = 8.0,
) -> ComposedMessage:
    """Compose a grounded message using LLM phrasing with strict validation & Stage 3 fallback."""
    fallback = compose_deterministic_fallback(
        sit=sit,
        category=category,
        merchant=merchant,
        trigger=trigger,
        customer=customer,
        cta=cta,
        rationale=rationale,
    )

    client = llm_client if llm_client is not None else (get_default_llm_client() if use_env_llm else None)
    if client is None:
        return fallback

    system_prompt, user_prompt = build_composer_prompt(
        sit=sit,
        trigger=trigger,
        objective=objective,
        cta=fallback.cta,
        fallback_body=fallback.body,
    )

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(client.complete, system_prompt, user_prompt, llm_timeout_seconds)
    try:
        raw_response = future.result(timeout=llm_timeout_seconds)
    except (FuturesTimeoutError, Exception) as exc:
        executor.shutdown(wait=False, cancel_futures=True)
        return ComposedMessage(
            body=fallback.body,
            template_params=fallback.template_params,
            cta=fallback.cta,
            send_as=fallback.send_as,
            suppression_key=fallback.suppression_key,
            rationale=f"{fallback.rationale} [fallback: llm_error:{type(exc).__name__}]",
        )
    else:
        executor.shutdown(wait=False)

    candidate_body = _clean_llm_output(raw_response)
    candidate_lines = [line.strip() for line in candidate_body.splitlines() if line.strip()]
    kind = str(trigger.get("kind") or "")
    wrong_shape = (
        len(candidate_lines) < 4
        if kind == "active_planning_intent"
        else len(candidate_lines) != 4
    )
    if wrong_shape:
        return ComposedMessage(
            body=fallback.body,
            template_params=fallback.template_params,
            cta=fallback.cta,
            send_as=fallback.send_as,
            suppression_key=fallback.suppression_key,
            rationale=f"{fallback.rationale} [fallback: validation_rejected:wrong_message_shape]",
        )

    if len(candidate_body) > 1200:
        return ComposedMessage(
            body=fallback.body,
            template_params=fallback.template_params,
            cta=fallback.cta,
            send_as=fallback.send_as,
            suppression_key=fallback.suppression_key,
            rationale=f"{fallback.rationale} [fallback: candidate_too_long]",
        )

    validation = validate_message(
        body=candidate_body,
        cta=fallback.cta,
        send_as=fallback.send_as,
        situation=sit,
    )
    if not validation.valid:
        return ComposedMessage(
            body=fallback.body,
            template_params=fallback.template_params,
            cta=fallback.cta,
            send_as=fallback.send_as,
            suppression_key=fallback.suppression_key,
            rationale=f"{fallback.rationale} [fallback: validation_rejected:{','.join(validation.errors)}]",
        )

    params = [ln.strip() for ln in candidate_body.splitlines() if ln.strip()][:5] or fallback.template_params
    return ComposedMessage(
        body=candidate_body,
        template_params=params,
        cta=fallback.cta,
        send_as=fallback.send_as,
        suppression_key=fallback.suppression_key,
        rationale=f"{fallback.rationale} [llm_phrased_validated]",
    )


def compose_deterministic_fallback(
    sit: Situation,
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None,
    cta: CtaType,
    rationale: str,
) -> ComposedMessage:
    """Compose a deterministic fallback message strictly from allowlisted context facts."""
    suppression_key = str(trigger.get("suppression_key") or "")
    if sit.send_as == "merchant_on_behalf" and customer is not None:
        body, params, final_cta = _compose_customer_message(
            sit=sit,
            category=category,
            merchant=merchant,
            trigger=trigger,
            customer=customer,
            cta=cta,
        )
    else:
        body, params, final_cta = _compose_merchant_message(
            sit=sit,
            category=category,
            merchant=merchant,
            trigger=trigger,
            cta=cta,
        )

    return ComposedMessage(
        body=body,
        template_params=params,
        cta=final_cta,
        send_as=sit.send_as,
        suppression_key=suppression_key,
        rationale=rationale,
    )
