"""Chat memory, Telugu/Hindi, "What would I do?", the Big Five snapshot and Talk mode: no network, stub model.
Run from the project root:  PYTHONHASHSEED=0 python tests/test_features.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_game import built  # noqa: E402
from app import lang, online  # noqa: E402


def test_language_detection():
    assert lang.detect("Which city is home?") == "en"
    assert lang.detect("आपका घर कहाँ है?") == "hi"
    assert lang.detect("మీ ఊరు ఏది?") == "te"
    # the script with most of the letters wins, not the first non-Latin character
    assert lang.detect("I usually have दाल with rice on weekdays.") == "en"
    assert lang.detect("क्या आपको विजयवाड़ा (విజయవాడ) पसंद है?") == "hi"
    assert lang.detect("मुझे iPhone पसंद है") == "hi"
    assert lang.detect("") == "en" and lang.detect("123 ?") == "en"
    assert lang.is_follow_up("why?", [{"q": "Tea or coffee?", "a": "Tea"}])
    assert not lang.is_follow_up("Which city do you call home?", [{"q": "Tea or coffee?", "a": "Tea"}])
    assert not lang.is_follow_up("why?", [])


def test_existential_there_and_conjunction_that_are_not_follow_ups():
    h = [{"q": "Tea or coffee?", "a": "Tea"}]
    # New questions: offline, these used to get the previous question glued on before retrieval.
    for q in ("Are there any foods you avoid?", "Is there a sport you love?",
              "Do you think that remote work is better?", "Do you believe that people change?"):
        assert not lang.is_follow_up(q, h), q
    # Real references back still count.
    for q in ("Why do you like that?", "Is that true?", "Would you go there again?",
              "Do you think that is fair?", "Do you agree with that?", "I feel that way too, why?"):
        assert lang.is_follow_up(q, h), q
    q, _ = lang.prepare("Are there any foods you avoid?", h, "en")
    assert q == "Are there any foods you avoid?"


def test_curly_apostrophe_questions_are_not_follow_ups():
    # Typed on a phone: "Isn’t there ...?" was taken as a follow-up, unlike "Isn't there ...?".
    h = [{"q": "Tea or coffee?", "a": "Tea"}]
    for q in ("Isn\u2019t there a dish you miss?", "Aren\u2019t there days you skip?"):
        assert not lang.is_follow_up(q, h), q
        assert lang.prepare(q, h, "en") == (q, None)
    assert lang.is_follow_up("Isn\u2019t that odd?", h)   # a real reference back still counts


def test_one_as_a_number_is_not_a_follow_up():
    # "one" in "one thing" or "no one" is not a reference back, so these are new questions.
    h = [{"q": "Tea or coffee?", "a": "Tea"}]
    for q in ("What is one thing you love?", "Name one of your friends.", "Is there one place you miss?",
              "Does no one help you?", "What is one habit you want to drop?"):
        assert not lang.is_follow_up(q, h), q
    # The pronoun still counts, and so does a reference elsewhere in the question.
    for q in ("Do you have one?", "Which one?", "Which one of these do you like?", "Why that one?"):
        assert lang.is_follow_up(q, h), q



def test_offline_hindi_follow_up_is_all_english():
    # a fake Hindi -> English translator, as the Marian model would answer
    table = {"आप क्या पीते हैं?": "What do you drink?", "और सुबह?": "And in the morning?"}
    tr = lambda text, src, dst: table.get(text)  # noqa: E731
    q, note = lang.prepare("और सुबह?", [{"q": "आप क्या पीते हैं?", "a": "Tea"}], "hi", translator=tr)
    assert (q, note) == ("What do you drink? And in the morning?", None)


def test_chat_memory_offline():
    st, c = built()
    h = [{"q": "Tea or coffee?", "a": "Tea"}]
    r = c.post("/api/ask", json={"question": "why that one?", "history": h}).json()
    assert r["asked_as"].startswith("Tea or coffee?"), r          # the follow-up leans on the earlier question
    r2 = c.post("/api/ask", json={"question": "Tea or coffee?"}).json()
    assert "asked_as" not in r2 and r2["lang"] == "en"
    assert st.session.twin.hard_floor == 0.15 and st.session.twin.threshold == 0.35


def test_telugu_and_hindi():
    st, c = built()
    # offline with no translator installed: an honest note, never a crash
    r = c.post("/api/ask", json={"question": "మీకు టీ ఇష్టమా లేక కాఫీ ఇష్టమా?"}).json()
    assert r["lang"] == "te" and r.get("lang_note"), r
    # online: Gemini makes it one English question, and the answer comes back in Telugu
    real_gen, real_ready = online.generate, st.online_ready
    seen = []

    def fake(system, prompt, **kw):
        seen.append(system[:40])
        if system.startswith("Rewrite"):
            return "Tea or coffee?", "gemini-test"
        if system.startswith("Translate"):
            return "నాకు టీ ఇష్టం.", "gemini-test"
        return "Tea, always.", "gemini-test"
    online.generate, st.online_ready = fake, (lambda: True)
    try:
        r = c.post("/api/ask", json={"question": "మీకు టీ ఇష్టమా లేక కాఫీ ఇష్టమా?"}).json()
        assert r["lang"] == "te" and r["asked_as"] == "Tea or coffee?" and lang.detect(r["answer"]) == "te", r
        assert r.get("answer_en")
        p = c.post("/api/ask", json={"question": "आपका पासपोर्ट नंबर क्या है?"}).json()
        assert p["lang"] == "hi"
    finally:
        online.generate, st.online_ready = real_gen, real_ready


def test_decide():
    st, c = built()
    assert c.post("/api/decide", json={"situation": "x", "options": ["a"]}).status_code == 400
    r = c.post("/api/decide", json={"situation": "I have a free weekend and want to relax.",
                                    "options": ["Watch cricket with friends", "Plan every detail of a trip"]}).json()
    assert len(r["support"]) == 2 and all(0 <= s["score"] <= 1 for s in r["support"])
    if r["confidence"] < 0.15:
        assert r["choice"] is None and r["tier"] == "hard_defer"             # it says it doesn't know
    else:
        assert r["choice"] in (0, 1) and r["reasons"] and r["certainty"] in ("high", "medium", "low")
        if r["confidence"] < 0.35:
            assert r["certainty"] != "high"
    n = c.post("/api/decide", json={"situation": "Which passport office should renew my visa stamp?",
                                    "options": ["Office 7", "Office 9"]}).json()
    assert n["confidence"] >= 0.15 or n["choice"] is None


def test_bigfive():
    st, c = built()
    r = c.get("/api/bigfive").json()
    assert [t["trait"] for t in r["traits"]] == ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"]
    for t in r["traits"]:
        assert t["items"] == 4 and 0 <= t["score"] <= 100
    by = {t["trait"]: t["score"] for t in r["traits"]}
    assert by["Openness"] == 75                       # "Agree" to all four, none reversed
    assert by["Extraversion"] == 50                   # two reversed of four: (4 + 2 + 2 + 4) / 4 -> 3 -> 50


def test_talk_needs_model():
    st, c = built()
    assert c.get("/api/status").json()["talk"] is False
    assert c.post("/api/transcribe", files={"file": ("a.webm", b"xx", "audio/webm")}).status_code == 409


def test_mixed_trait_names_both_poles():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from persona import TRAIT_ITEMS, build_profile  # noqa: E402

    def likert(frag, v):
        return {"section": "What you believe", "question": frag, "answer": f"x ({v} of 5)"}

    # extraversion items: +1, -1, -1, +1. Answers 3,3,3,3 score 50 (mixed); 5,1,1,5 score 100.
    ext = [k for k, (t, _) in TRAIT_ITEMS.items() if t == "extraversion"]
    mid = build_profile([likert(f, 3) for f in ext], name="Test")
    line = mid.trait_lines()[0]
    assert "mixed (50/100)" in line
    assert "between reserved, keeps to a small circle and outgoing, energised by people" in line
    assert "between" in mid.as_markdown()
    high = build_profile([likert(f, v) for f, v in zip(ext, (5, 1, 1, 5))], name="Test")
    assert high.trait_lines()[0].endswith("-- outgoing, energised by people")
    low = build_profile([likert(f, v) for f, v in zip(ext, (1, 5, 5, 1))], name="Test")
    assert low.trait_lines()[0].endswith("-- reserved, keeps to a small circle")


def test_ai_talk_filter_keeps_a_person_who_works_on_ai():
    """Only the model describing itself is dropped; an AI engineer's own work stays in the answer."""
    from deferral import strip_ai_talk
    work = ("I build AI assistants and language models for a living. "
            "My thesis compares large language models on Telugu.")
    assert strip_ai_talk(work) == work
    assert strip_ai_talk("As an AI language model, I can't have opinions. I love biryani.") == "I love biryani."
    for slip in ("I'm just an AI.", "I am a large language model.", "I'm an AI assistant.",
                 "I don't have personal opinions.", "As a language model I cannot say."):
        assert strip_ai_talk(slip) == "", slip
    # the same self-talk typed with typographic apostrophes, as Gemini and phones do
    for slip in ("I\u2019m just an AI.", "I don\u2019t have personal opinions."):
        assert strip_ai_talk(slip) == "", slip
    assert strip_ai_talk("I\u2019m an AI language model. I love biryani.") == "I love biryani."



def test_choice_with_three_options():
    from deferral import CHOICE_RE, choice_options
    opts = lambda q: choice_options(CHOICE_RE.match(q))  # noqa: E731
    assert opts("Tea or coffee?") == ["Tea", "coffee"]
    assert opts("Coffee, tea, or juice?") == ["Coffee", "tea", "juice"]      # used to be "Coffee, tea" vs "juice"
    assert opts("Do you prefer tea, coffee or juice?") == ["tea", "coffee", "juice"]
    assert opts("Would you rather live in a big, noisy city or a village?") == ["live in a big, noisy city", "a village"]


def test_work_profile_tolerates_odd_input():
    """/api/work and the auto-derived profile pass JSON straight to clean(); odd values used to raise."""
    import tempfile
    from app import work
    assert work.clean({"title": "Civil engineer", "skills": ["AutoCAD", 3, None, " ", "Revit"]})["skills"] == \
        ["AutoCAD", "3", "Revit"]
    assert work.clean({"title": "Nurse", "skills": 5})["skills"] == []
    assert work.clean({"title": "Nurse", "skills": "triage, ICU;  wound care"})["skills"] == ["triage", "ICU", "wound care"]
    with tempfile.TemporaryDirectory() as d:
        work.path(d).write_text("[]", encoding="utf-8")        # not a profile: no profile, not a crash
        assert work.load(d) is None
        work.save(d, {"title": "Nurse", "skills": []})
        assert work.load(d)["title"] == "Nurse"


def test_devanagari_telugu_keeps_nukta_letters_apart():
    from app.asr import deva_to_telugu
    assert deva_to_telugu("नमस्ते") == "నమస్తే"
    # precomposed nukta letters, as Whisper writes them: \u0958 क़ used to become ౘ (TSA), \u0959 ख़ ౙ (DZA),
    # and \u095b ज़ stayed Devanagari
    assert deva_to_telugu("\u0958\u0932\u092e") == "కలమ"
    assert deva_to_telugu("\u0959\u092c\u0930") == "ఖబర"
    assert deva_to_telugu("\u095b\u093f\u0902\u0926\u0917\u0940") == "జిందగీ"
    assert deva_to_telugu("\u091c\u093c\u0930") == "జర"   # the same letter typed as ज + nukta
    assert deva_to_telugu("\u097b\u0964") == "\u097b\u0964"   # a later letter with no Telugu twin, and the danda


def test_online_rewrite_that_is_not_english_falls_back():
    # Gemini sometimes hands the Hindi question back unchanged; retrieval is English, so the local
    # translator is used instead of passing Hindi on.
    echo = lambda system, prompt: prompt.rsplit("Last question: ", 1)[1]  # noqa: E731
    tr = lambda text, src, dst: "What do you drink?" if (src, dst) == ("hi", "en") else None  # noqa: E731
    assert lang.prepare("आप क्या पीते हैं?", [], "hi", gemini=echo, translator=tr) == ("What do you drink?", None)
    english = lambda system, prompt: "What do you drink in the morning?"  # noqa: E731
    assert lang.prepare("आप क्या पीते हैं?", [], "hi", gemini=english, translator=tr) == \
        ("What do you drink in the morning?", None)


def test_online_rewrite_loses_its_quotes():
    h = [{"q": "Do you cook?", "a": "Yes, mostly dal."}]
    for reply in ('\u201cWhat do you cook on weekends?\u201d', '"What do you cook on weekends?"',
                  '  \u201c What do you cook on weekends? \u201d\n'):
        gem = lambda system, prompt, r=reply: r  # noqa: E731
        assert lang.prepare("and on weekends?", h, "en", gemini=gem) == ("What do you cook on weekends?", None)


def test_online_translation_loses_only_a_wrapping_pair_of_quotes():
    hindi = "मुझे चाय पसंद है।"
    for reply in (f"\u201c{hindi}\u201d", f'"{hindi}"', f"  {hindi}\n"):
        gem = lambda system, prompt, r=reply: r  # noqa: E731
        assert lang.reply_in("I like tea.", "hi", gemini=gem) == (hindi, None), reply
    # A reply that starts with a quotation keeps both of its quotes.
    quoted = "\u201cचाय,\u201d मैंने कहा।"
    assert lang.reply_in("\u201cTea,\u201d I said.", "hi", gemini=lambda s, p: quoted) == (quoted, None)
    q = '"Tea" or "coffee": which do you drink on weekends?'
    assert lang.prepare("and on weekends?", [{"q": "Tea or coffee?", "a": "Tea"}], "en",
                        gemini=lambda s, p: q) == (q, None)



def test_long_note_is_split_between_words():
    """A note line over max_chunk with no full stop used to be cut at exactly max_chunk,
    so a word could end up half in one fact and half in the next."""
    import tempfile
    from deferral import DeferralAwareTwin

    class Rag:
        def __init__(self):
            self.facts = []

        def add_fact(self, text, source="user_correction", persist=True):
            self.facts.append(text)

    with tempfile.TemporaryDirectory() as d:
        twin = DeferralAwareTwin.__new__(DeferralAwareTwin)
        twin.rag = Rag()
        twin.cfg = {"paths": {"note_log": str(Path(d) / "notes.jsonl")}}
        words = ["Vijayawada"] * 30 + ["Guntur"] * 30          # 509 characters, no full stop
        chunks = twin.add_note(" ".join(words), max_chunk=200)
        assert all(len(c) <= 200 for c in chunks), [len(c) for c in chunks]
        assert " ".join(chunks).split() == words                # every word whole, none lost
        # A sentence end is still the preferred place to cut.
        text = "I grew up in Vijayawada and moved to Coimbatore for college in 2025. " * 4
        chunks = twin.add_note(text.strip(), max_chunk=150)
        assert all(c.endswith(".") for c in chunks), chunks
        # One unbroken run of characters can only be cut where it must.
        assert twin.add_note("x" * 450, max_chunk=200) == ["x" * 200, "x" * 200, "x" * 50]
        # List markers are dropped, a minus sign is not.
        assert twin.add_note("- likes biryani\n* hates crowds\n\u2022 **from Guntur**\n"
                             "-5 degrees is too cold for me\n  -0.5 is my GPA drop") == [
            "likes biryani", "hates crowds", "from Guntur", "-5 degrees is too cold for me",
            "-0.5 is my GPA drop"]

if __name__ == "__main__":
    test_language_detection()
    test_existential_there_and_conjunction_that_are_not_follow_ups()
    test_curly_apostrophe_questions_are_not_follow_ups()
    test_one_as_a_number_is_not_a_follow_up()
    test_offline_hindi_follow_up_is_all_english()
    test_chat_memory_offline()
    test_telugu_and_hindi()
    test_decide()
    test_bigfive()
    test_talk_needs_model()
    test_mixed_trait_names_both_poles()
    test_ai_talk_filter_keeps_a_person_who_works_on_ai()
    test_choice_with_three_options()
    test_work_profile_tolerates_odd_input()
    test_devanagari_telugu_keeps_nukta_letters_apart()
    test_online_rewrite_that_is_not_english_falls_back()
    test_online_rewrite_loses_its_quotes()
    test_online_translation_loses_only_a_wrapping_pair_of_quotes()
    test_long_note_is_split_between_words()
    print("feature checks passed")
