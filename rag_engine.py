"""Local retrieval and plain-English clinical/patient grounded explanation engine. No external requests."""
import json
import re
from pathlib import Path
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KB = {row["id"]: row for row in json.loads(Path(__file__).with_name("knowledge_base.json").read_text("utf-8"))}
IDS = list(KB)
VEC = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
MATRIX = VEC.fit_transform([" ".join(str(KB[k][v]) for v in ("id", "category", "title", "content")) for k in IDS])
MODELS = ("qwen3:1.7b", "gemma3:1b")
FALLBACK = "Offline Plain-English Grounded Summary (Start Ollama for qwen3:1.7b)"
SCOPE = (
    "Out of scope: I am strictly grounded to explain this Diabetic Retinopathy eye scan, "
    "the clinical severity stage, the retinal measurements, and this system's validated benchmarks."
)

# Plain-English descriptions for every ICDR grade
GRADE_PLAIN = {
    0: (
        "No visible signs of diabetic eye damage were found in this fundus photo. The tiny blood vessels "
        "at the back of the eye (the retina) appear clear and healthy right now."
    ),
    1: (
        "Very early, mild diabetic changes were detected—typically tiny red dots (microaneurysms) on the "
        "small blood vessels of the retina. Everyday vision is usually unaffected at this early stage."
    ),
    2: (
        "Moderate diabetic changes were detected in the tiny blood vessels at the back of the eye. "
        "This goes beyond a few early dots and usually involves noticeable small bleeds or yellow fluid "
        "deposits (exudates), though it has not reached the severe or advanced stages."
    ),
    3: (
        "Severe non-proliferative diabetic changes were detected. Many tiny blood vessels in the retina "
        "are weakened, leaking, or blocked, putting the eye at high risk of developing sight-threatening "
        "bleeding without timely clinical management."
    ),
    4: (
        "Proliferative (advanced) diabetic retinopathy was detected. At this stage, fragile abnormal new "
        "blood vessels or internal bleeding can form inside the eye, posing a direct risk to sight without "
        "prompt clinical intervention."
    ),
}

# Clinic-aware guidance (does NOT tell an ophthalmologist using a fundus camera to "book an ophthalmologist")
ACTION_PLAIN = {
    0: (
        "No urgent intervention is indicated by this scan. Routine periodic diabetic eye monitoring "
        "(typically once a year) along with steady control of blood sugar, blood pressure, and cholesterol "
        "is generally appropriate."
    ),
    1: (
        "No immediate procedure is typically required at this early stage. Periodic follow-up imaging "
        "(typically every 6 to 12 months) and steady blood-sugar and blood-pressure management are generally "
        "advised, with the exact interval guided by clinical review."
    ),
    2: (
        "Closer follow-up monitoring (typically every 3 to 6 months) and full clinical correlation—"
        "including checking for fluid swelling near the center of vision (macular edema)—are generally "
        "advised, alongside tight control of blood sugar and blood pressure."
    ),
    3: (
        "Close retinal monitoring and timely clinical evaluation for preventive treatment options "
        "(such as targeted anti-VEGF eye injections or laser therapy) are typically considered at this "
        "stage to prevent progression to sight-threatening bleeding."
    ),
    4: (
        "Priority clinical verification and active sight-protecting treatment planning—such as anti-VEGF "
        "eye injections, panretinal laser therapy, or vitreoretinal assessment—are typically indicated "
        "at this advanced stage."
    ),
}

BIO_PLAIN = {
    "BIO-1": ("overall photo brightness", "was darker than average", "was brighter than average"),
    "BIO-2": ("light-to-dark contrast", "was softer than usual", "showed higher contrast than usual"),
    "BIO-3": ("bright-vs-dark spot balance", "showed more dark patches than usual", "showed noticeably more bright spots (such as yellow fluid deposits/exudates) than a typical healthy eye"),
    "BIO-4": ("bright yellow spot level", "showed fewer bright spots than usual", "showed elevated bright patches that often match yellow fluid deposits (exudates)"),
    "BIO-5": ("strongest bright highlights", "had lower peak brightness than usual", "showed strong bright highlights in the retinal image"),
    "BIO-6": ("red-to-green color balance", "appeared less red-tinted than usual", "appeared more red-tinted than usual"),
    "BIO-7": ("dark spot fraction", "had fewer dark pixels than usual", "showed more dark pixels that can appear with tiny retinal bleeds"),
    "BIO-8": ("blood vessel sharpness and focus", "showed softer vessel edges or slight blur", "showed sharper fine vessel edges than average"),
}

# Natural patient & clinician questions that should ALWAYS stay in scope for the active scan
IN_SCOPE_PATTERNS = re.compile(
    r"\b("
    r"what.*happening|happening|explain|meaning|mean|simple|simply|plain|patient|understand|"
    r"serious|severe|mild|moderate|proliferative|normal|healthy|danger|dangerous|risk|safe|blind|blindness|vision|sight|"
    r"eye|eyes|retina|retinal|fundus|scan|photo|image|picture|report|result|results|finding|findings|"
    r"grade|stage|score|confidence|probability|chance|percent|percentage|"
    r"doctor|ophthalmologist|specialist|specialists|hospital|clinic|treatment|treat|cure|laser|injection|vegf|medicine|next|follow-?up|monitor|monitoring|action|refer|referral|guidance|"
    r"heatmap|grad-?cam|red|yellow|blue|green|color|colour|bright|dark|spot|spots|bleed|bleeding|hemorrhage|exudate|vessel|vessels|lesion|lesions|macular|edema|"
    r"model|models|ai|cnn|base|cascade|handoff|blend|gate|gates|threshold|thresholds|ensemble|weight|weights|alpha|"
    r"biomarker|biomarkers|feature|features|measurement|measurements|z-?score|skewness|sharpness|contrast|"
    r"benchmark|benchmarks|accuracy|qwk|kappa|f1|sensitivity|specificity|aptos|idrid|eyepacs|overfit|overfitting|calibration|camera|audit|diabetic|diabetes|retinopathy|dr|npdr|pdr|icdr"
    r")\b",
    re.I,
)


class LocalOnly(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


HTTP = build_opener(ProxyHandler({}), LocalOnly())


def local(path, payload=None, timeout=60):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    req = Request("http://127.0.0.1:11434/api/" + path, data=body, headers={"Content-Type": "application/json"})
    with HTTP.open(req, timeout=timeout) as response:
        return json.loads(response.read(250000))


def ready():
    try:
        return [r["name"] for r in local("tags", timeout=2.0)["models"] if r["name"] in MODELS]
    except (OSError, ValueError, TypeError, KeyError):
        return []


def retrieve(question):
    scores = cosine_similarity(VEC.transform([question]), MATRIX)[0]
    indexes = scores.argsort()[::-1][:3]
    return [(IDS[i], float(scores[i])) for i in indexes]


def _top_biomarker_sentences(scan):
    if not scan.get("scaled"):
        return [
            "The eye-measurement scaler was inactive for this run, so the AI relied primarily on the visual eye photo itself."
        ]
    rows = sorted(scan["bio"], key=lambda b: abs(b["z"]), reverse=True)[:2]
    lines = []
    for r in rows:
        bid = r["id"]
        label, low_desc, high_desc = BIO_PLAIN.get(bid, (r["name"].lower(), "was lower than average", "was higher than average"))
        direction = high_desc if r["z"] >= 0 else low_desc
        lines.append(
            f"Two eye measurements stood out: {label} ({r['name']}, z = {r['z']:+.2f}) {direction} [{bid}]."
            if not lines
            else f"Also, {label} ({r['name']}, z = {r['z']:+.2f}) {direction} [{bid}]."
        )
    return lines


def _cascade_plain(scan):
    grade = scan["grade"]
    if scan["mode"] == "full":
        p_ge2 = scan["base"][1]
        p_gt2 = scan["final"][2]
        p_gt3 = scan["final"][3]
        g2, g3 = scan["gates"][2], scan["gates"][3]
        if p_ge2 >= 0.5:
            return (
                f"First, 4 general AI screening models checked the full eye photo and estimated a {p_ge2:.1%} chance "
                f"of Moderate DR or higher (Grade 2+). Next, 3 specialist AI models took a closer look to separate "
                f"Moderate, Severe, and Proliferative disease. After combining both teams, the final risk score for "
                f"Severe or higher was {p_gt2:.1%} (alert cutoff {g2:.1%}) and for Proliferative was {p_gt3:.1%} "
                f"(alert cutoff {g3:.1%}), confirming Grade {grade} ({scan['stage']}) [ARCH-CASCADE]."
            )
        return (
            f"First, 4 general AI screening models checked the eye and found a low chance ({p_ge2:.1%}) of Moderate "
            f"or advanced disease, and the 3 upper-stage specialist models agreed that no advanced-stage alert was "
            f"needed, confirming Grade {grade} ({scan['stage']}) [ARCH-CASCADE]."
        )
    return (
        f"This scan ran in {scan['mode_label']} mode using standard 50% decision cutoffs without the 3-specialist "
        f"cascade, assigning Grade {grade} ({scan['stage']}) with {scan['confidence']:.1%} confidence [MODES]."
    )


def _plain_fallback_explanation(scan):
    grade = scan["grade"]
    gid = f"ICDR-{grade}"
    bio_text = " ".join(_top_biomarker_sentences(scan))
    sec1 = (
        f"1. What the AI Found\n"
        f"This eye scan is graded as Grade {grade} ({scan['stage']}) with {scan['confidence']:.1%} confidence [{gid}]. "
        f"{GRADE_PLAIN[grade]} "
        f"On the Live Grad-CAM focus map, the bright red and yellow glowing areas mark the exact spots on the retina "
        f"that influenced this assessment most [{gid}]."
    )
    sec2 = (
        f"2. Why the AI Made This Decision (In Simple Terms)\n"
        f"{_cascade_plain(scan)} {bio_text}"
    )
    sec3 = (
        f"3. Clinical Guidance & Follow-Up\n"
        f"{ACTION_PLAIN[grade]} [{gid}] This AI result serves as a screening decision-support aid and should be "
        f"verified alongside direct clinical examination [LIMITS]."
    )
    return f"{sec1}\n\n{sec2}\n\n{sec3}"


def _build_scan_context(scan):
    grade = scan["grade"]
    gid = f"ICDR-{grade}"
    lines = [
        f"- Locked AI Result (DO NOT CHANGE): Grade {grade} ({scan['stage']}), Confidence {scan['confidence']:.1%} [{gid}].",
        f"- Plain meaning of Grade {grade}: {GRADE_PLAIN[grade]} [{gid}]",
        f"- Clinical Guidance & Follow-Up: {ACTION_PLAIN[grade]} [{gid}]",
        f"- How the AI models decided: {_cascade_plain(scan)}",
        "- Grad-CAM focus map meaning: Warm red and yellow glowing regions show where the AI focused most strongly on the retina; it indicates model attention rather than a standalone clinical diagnosis [LIMITS].",
    ]
    for s in _top_biomarker_sentences(scan):
        lines.append(f"- Key eye measurement: {s}")
    if scan.get("specialist"):
        m, sv, pr = scan["specialist"]
        lines.append(
            f"- 3-Specialist breakdown (for advanced stages): Moderate {m:.1%}, Severe {sv:.1%}, Proliferative {pr:.1%} [ARCH-CASCADE]."
        )
    return "\n".join(lines)


def _call_qwen(model, system_prompt, user_prompt, max_tokens=360):
    out = local(
        "chat",
        {
            "model": model,
            "think": False,
            "stream": False,
            "keep_alive": 0,
            "options": {
                "num_ctx": 1536,
                "num_predict": max_tokens,
                "temperature": 0.25,
                "num_thread": 4,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt + " /no_think"},
            ],
        },
        timeout=60,
    )
    text = out["message"]["content"]
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"^#+\s*", "", text, flags=re.M)
    return text.strip()


def respond(scan, model, question=None, use_llm=True):
    if model not in MODELS:
        raise ValueError("Select a supported local language model.")

    grade = scan["grade"]
    gid = f"ICDR-{grade}"
    scan_ctx = _build_scan_context(scan)

    # ---- MODE A: Full 3-Part Scan Explanation ("Generate plain-English summary") ----
    if question is None:
        fallback_answer = _plain_fallback_explanation(scan)
        answer = fallback_answer
        badge = FALLBACK

        if use_llm:
            sys_msg = (
                "You are a clear, plain-English clinical screening explainer writing a summary that both a patient "
                "and a clinician can read easily. Follow these strict rules:\n"
                "1. NEVER change or contradict the locked Grade, stage name, percentages, or clinical guidance.\n"
                "2. Write in simple, everyday English. Avoid heavy math or jargon—if you mention a term like "
                "'exudates' or 'cascade', briefly explain it in plain words.\n"
                "3. NEVER tell the user to 'book an appointment with an ophthalmologist' or 'see an eye doctor', "
                "because this fundus photograph may already be captured by an ophthalmologist in a clinic. Instead, "
                "state the recommended monitoring interval, clinical correlation/management considerations, and a "
                "brief note that AI output requires direct clinical verification.\n"
                "4. Keep these EXACT three numbered section headings on their own lines:\n"
                "1. What the AI Found\n"
                "2. Why the AI Made This Decision (In Simple Terms)\n"
                "3. Clinical Guidance & Follow-Up\n"
                "5. Put the grade meaning in Section 1, the AI decision + eye measurements in Section 2, and ONLY "
                "the follow-up/management guidance + brief decision-support note in Section 3 (2 to 3 clear sentences "
                "per section, 155-205 words total). Keep bracketed source tags like [ICDR-2], [ARCH-CASCADE], [BIO-3], [LIMITS].\n"
                "6. Do NOT use markdown asterisks, bullet points, or extra headings."
            )
            user_msg = (
                f"Write a clear, easy-to-understand clinical screening summary using ONLY these verified scan facts:\n\n"
                f"{scan_ctx}"
            )
            try:
                generated = _call_qwen(model, sys_msg, user_msg, max_tokens=360)
                has_grade = re.search(rf"\bgrade\s*{grade}\b", generated, re.I)
                has_sections = all(f"{n}." in generated for n in (1, 2, 3))
                bad_referral = re.search(r"\b(book an? appointment|see an? (ophthalmologist|eye doctor)|visit an? (ophthalmologist|eye doctor))\b", generated, re.I)
                if generated and len(generated) >= 120 and has_grade and has_sections and not bad_referral:
                    answer = generated
                    badge = f"{model} · plain-English RAG"
            except (OSError, KeyError, TypeError, ValueError):
                pass

        sources = list(dict.fromkeys(re.findall(r"\[([A-Z0-9-]+)\]", answer)))
        if gid not in sources:
            sources.insert(0, gid)
        return {"answer": answer, "sources": sources, "badge": badge}

    # ---- MODE B: Interactive Grounded Q&A ("Ask grounded AI") ----
    q_clean = question.strip()
    hits = retrieve(q_clean)
    is_in_scope = bool(IN_SCOPE_PATTERNS.search(q_clean)) or (hits[0][1] >= 0.08)

    if not is_in_scope:
        return {"answer": SCOPE, "sources": [], "badge": "Scope guardrail"}

    kb_chunks = []
    for key, score in hits:
        if score >= 0.05:
            kb_chunks.append(f"[{key}] {KB[key]['title']}: {KB[key]['content']}")
    if not kb_chunks:
        kb_chunks.append(f"[{gid}] {KB[gid]['title']}: {KB[gid]['content']}")
        kb_chunks.append(f"[LIMITS] {KB['LIMITS']['title']}: {KB['LIMITS']['content']}")

    q_low = q_clean.lower()
    if re.search(r"\b(heatmap|grad-?cam|red|yellow|blue|color|colour|glowing)\b", q_low):
        fallback_qa = (
            f"The bright red and yellow glowing areas on the Grad-CAM focus map highlight the exact retinal regions "
            f"that influenced the AI most for its Grade {grade} ({scan['stage']}) prediction [{gid}]. "
            f"It supports visual review during the eye exam, while final assessment relies on direct clinical verification [LIMITS]."
        )
    elif re.search(r"\b(specialist|specialists|cascade|base|handoff|blend|gate|models?)\b", q_low):
        fallback_qa = _cascade_plain(scan)
    elif re.search(r"\b(biomarker|biomarkers|feature|z-?score|skewness|sharpness|bright|dark|spot|spots)\b", q_low):
        fallback_qa = " ".join(_top_biomarker_sentences(scan))
    elif re.search(r"\b(what.*happening|happening|explain|mean|meaning|simple|simply|serious|blind|vision|do now|next|follow-?up|treatment|guidance)\b", q_low):
        fallback_qa = (
            f"In simple terms, this eye scan shows Grade {grade} ({scan['stage']}) with {scan['confidence']:.1%} confidence [{gid}]. "
            f"{GRADE_PLAIN[grade]} "
            f"{ACTION_PLAIN[grade]} [{gid}]"
        )
    else:
        fallback_qa = " ".join(f"{KB[k]['content']} [{k}]" for k, sc in hits if sc >= 0.05) or f"{GRADE_PLAIN[grade]} [{gid}]"

    answer = fallback_qa
    badge = FALLBACK

    if use_llm:
        sys_msg = (
            "You are a helpful, plain-English Diabetic Retinopathy screening assistant supporting a clinical eye exam. "
            "Answer the user's question clearly in 3 to 5 simple, easy-to-understand sentences. "
            "Use ONLY the provided scan facts and knowledge base excerpts. "
            "NEVER contradict the locked Grade, NEVER invent facts, and NEVER tell the user to 'book an appointment "
            "with an ophthalmologist' (since this fundus photo may already be taken inside an eye clinic). "
            "Include bracketed citations like [ICDR-2] or [ARCH-CASCADE] naturally. No markdown asterisks or bullet lists."
        )
        user_msg = (
            f"Question: {q_clean}\n\n"
            f"Current Scan Facts:\n{scan_ctx}\n\n"
            f"Relevant Knowledge Base Excerpts:\n" + "\n".join(kb_chunks)
        )
        try:
            generated = _call_qwen(model, sys_msg, user_msg, max_tokens=260)
            bad_referral = re.search(r"\b(book an? appointment|see an? (ophthalmologist|eye doctor)|visit an? (ophthalmologist|eye doctor))\b", generated, re.I)
            if generated and len(generated) >= 35 and not bad_referral:
                answer = generated
                badge = f"{model} · plain-English RAG"
        except (OSError, KeyError, TypeError, ValueError):
            pass

    sources = list(dict.fromkeys(re.findall(r"\[([A-Z0-9-]+)\]", answer)))
    if not sources:
        sources = [gid]
    return {"answer": answer, "sources": sources, "badge": badge}
