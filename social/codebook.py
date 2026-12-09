"""
Search terms and codebook for the Bluesky study of posts about peer review.

Everything here is a first draft to be revised after hand-coding a validation
sample: keep patterns that are precise, drop or narrow those that are not.
Patterns are case-insensitive regular expressions matched against post text.
"""

# --- Collection ------------------------------------------------------------------

# Searches for posts about reviewing and editing. Kept specific: "review" alone
# would pull in film and product reviews.
REVIEW_QUERIES = [
    '"peer review"', '"peer reviewer"', '"peer reviewing"', '"reviewer 2"', '"reviewer #2"',
    '"referee report"', '"review request"', '"asked to review"', '"review invitation"',
    '"reviewer invitation"', '"desk reject"', '"desk rejected"', '"handling editor"',
    '"associate editor"', '"journal editor"', '"find reviewers"', '"reviewer fatigue"',
    '"paper mill"', '"special issue"', '"publish or perish"', '"unpaid review"',
    '"pay reviewers"', '"paying reviewers"', '"review crisis"',
]

# Searches aimed at each proposed reform, so that every reform is found the same way.
# (Paying reviewers had its own searches above from the start; these give every other
# reform the same chance.) Phrases common outside academia are paired with "paper(s)",
# which Bluesky search requires alongside the phrase.
REFORM_QUERIES = {
    "pay_reviewers": ['"compensate reviewers"', '"paid peer review"'],
    "faster_deadlines": ['"review deadline"', '"faster turnaround" review'],
    "evaluate_best_work": ['"narrative CV"', '"CoARA"', '"DORA declaration"', '"quality over quantity" papers',
                           '"best five papers"', '"top five papers"', '"stop counting papers"'],
    "submission_fees": ['"submission fee"', '"submission fees"'],
    "desk_rejection": ['"more desk rejections"', '"desk reject more"'],
    "submission_caps": ['"publish less"', '"fewer papers"', '"limit submissions"'],
    "review_credit": ['"credit for reviewing"', '"review credit"', '"reviewer recognition"'],
    "reciprocity_rule": ['"for every paper you submit"', '"review before you submit"'],
    "portable_review": ['"portable review"', '"portable peer review"', '"transfer reviews"', '"review commons"'],
    "ai_review_assist": ['"AI-assisted review"', '"AI peer review"', '"LLM peer review"'],
    "expand_reviewer_pool": ['"reviewer training"', '"train reviewers"', '"reviewer pool"'],
    "publish_review_curate": ['"publish review curate"', '"reviewed preprint"', '"post-publication review"',
                              '"eLife model"'],
    "open_review": ['"open review"', '"open peer review"', '"publish the reviews"', '"signed reviews"'],
    "publisher_reform": ['"diamond open access"', '"nonprofit publishing"', '"limit special issues"'],
    "funding_lottery": ['"funding lottery"', '"grant lottery"', '"partial lottery"'],
}

# A basket of generic academic phrases, searched only to count posts per month.
# It is the denominator that separates "people talk more about review" from
# "more academics are on Bluesky".
ACADEMIC_BASELINE_QUERIES = [
    '"new paper"', '"our paper"', '"my paper"', '"preprint"', '"postdoc"',
    '"PhD student"', '"grant proposal"', '"conference talk"',
]

# Words that make a matched post about scholarly publishing rather than, say, a
# film review or a magazine's special issue.
ACADEMIC_CONTEXT = r"journal|manuscript|paper|preprint|referee|reviewer|editor|submission|submitted|" \
                   r"publish|publication|article|academi|research|scholar|phd|postdoc|faculty|tenure"

# Profile words used to keep academics when building the author panel.
ACADEMIC_PROFILE = r"professor|prof\b|lecturer|phd|postdoc|researcher|scientist|scholar|" \
                   r"university|universit|college|institute|lab\b|faculty|fellow|\.edu|\.ac\."

# --- Topics: what posts complain about or describe ---------------------------------

TOPICS = {
    "reviewer_burden": r"too many (review )?requests|review requests|reviewer fatigue|can'?t find reviewers|"
                       r"declin\w* to review|asked to review|\d+ (review )?invitations|no one (will|wants to) review",
    "delays": r"still under review|months? (in|under) review|waiting (for|on) (the )?review|"
              r"slow review|review (took|takes) \d+",
    "review_quality": r"reviewer 2|reviewer #2|didn'?t (even )?read|clearly didn'?t read|lazy review|"
                      r"bad review|unhelpful review|nonsense review",
    "ai_in_review": r"chatgpt|llm|large language model|ai[- ]generated|generative ai|written by ai|\bai\b.*review",
    "fraud_integrity": r"paper mill|fake review|peer review ring|retraction|citation cartel|predatory",
    "editor_burden": r"handling editor|associate editor|editorial (work|burden|load)|as an editor|editor here",
    "unpaid_labour": r"unpaid|free labou?r|for free|volunteer labou?r|publishers? profit|\bapc\b|article processing",
    "volume_pressure": r"publish or perish|too many papers|hyper-?prolific|salami|least publishable|"
                       r"number of papers|paper count|publication count|quantity over quality",
    "special_issues": r"special issue|guest editor|mdpi|frontiers|hindawi",
}

# --- Interventions: what posts propose, and how each maps to the model ----------------
# lever: the model parameter that represents it, or "new" if it needs new structure.
# status: built (in v4), easy (a small addition), new (needs new structure).

INTERVENTIONS = {
    "pay_reviewers": {
        "pattern": r"pay (the )?reviewers|paying reviewers|paid (peer )?review|compensat\w* reviewers|honorari",
        "lever": "paying_journals, price, price_rule", "status": "built"},
    "faster_deadlines": {
        "pattern": r"(shorter|strict|tight) deadlines?|review deadlines?|\d+ days? to review|fast(er)? turnaround",
        "lever": "deadline_weeks", "status": "built"},
    "evaluate_best_work": {
        "pattern": r"best (\d+|three|five|few) papers|top (\d+|five) papers|narrative cv|\bdora\b|coara|"
                   r"quality over quantity|judge (people|researchers) on|stop counting papers",
        "lever": "topx_share, funding_topx_share, retention_topx_share", "status": "built"},
    "submission_fees": {
        "pattern": r"submission fees?|charge (a fee )?to submit|fee to submit",
        "lever": "submission_cost", "status": "built"},
    "desk_rejection": {
        "pattern": r"desk reject\w* more|more desk rejections|desk reject more|editors? should (screen|triage)",
        "lever": "desk_factor", "status": "built"},
    "submission_caps": {
        "pattern": r"limit (the )?number of (papers|submissions)|limit submissions|cap (on )?(papers|submissions)|"
                   r"publish less|fewer papers|word limit for (scientists|researchers)",
        "lever": "new: cap on submissions per researcher per year", "status": "easy"},
    "review_credit": {
        "pattern": r"credit for review|review credit|recogni\w+ (for )?review|reviewer recognition|publons|orcid.*review|"
                   r"count reviews? (in|for|toward) (promotion|tenure|evaluation)",
        "lever": "reviews_willing rising with credit", "status": "easy"},
    "reciprocity_rule": {
        "pattern": r"review (\d+|three|two) (papers )?for (each|every)|for every (paper|submission).*review|"
                   r"for every paper you submit|must review before|review before you submit",
        "lever": "new: reviews owed per submission", "status": "easy"},
    "portable_review": {
        "pattern": r"portable (peer )?review|transfer(red)? reviews|review commons|cascad\w+ review|share reviews",
        "lever": "new: reviews reused down the cascade", "status": "easy"},
    "ai_review_assist": {
        "pattern": r"ai (could|should|to) (help|assist|screen)|use (ai|llms?) (for|in) review|"
                   r"ai-assisted review|ai peer review|llm peer review",
        "lever": "rush_noise, time_per_review", "status": "easy"},
    "expand_reviewer_pool": {
        "pattern": r"(train|involve|invite) (early[- ]career|phd students|postdocs) (as|to) review|"
                   r"reviewer training|train reviewers|global south reviewers|(bigger|expand\w*|grow\w*) (the )?reviewer pool",
        "lever": "reviews_willing, population", "status": "easy"},
    "publish_review_curate": {
        "pattern": r"publish[, -]+(then )?review|publish,? review,? curate|elife model|preprint review|"
                   r"post-publication review|reviewed preprint",
        "lever": "new: no accept/reject gate", "status": "new"},
    "open_review": {
        "pattern": r"open (peer )?review|publish (the )?reviews|signed reviews|transparent review",
        "lever": "new: reviewer reputation", "status": "new"},
    "publisher_reform": {
        "pattern": r"limit special issues|nonprofit publish|diamond open access|boycott \w+ publisher|"
                   r"end (the )?apc",
        "lever": "new: publishers as agents", "status": "new"},
    "funding_lottery": {
        "pattern": r"(grant|funding) lotter|partial lotter|random(ised|ized)? funding",
        "lever": "new: lottery evaluation rule", "status": "new"},
}
