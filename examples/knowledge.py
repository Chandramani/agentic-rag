"""Sample sources for a fictional product, Tidewater Notes.

Three sources of different kinds:
- docs:    help articles (prose)
- tickets: resolved support tickets (prose, with error codes)
- plans:   a database table of plans and limits (rows)
"""
from __future__ import annotations

import sqlite3

from agentic_rag.brain import RuleBrain
from agentic_rag.corpus import chunk_document
from agentic_rag.retrieval import HybridRetriever
from agentic_rag.tools import search_tool, table_tool

DOCS = {
    "sharing": ("Sharing a notebook",
                "To share a notebook, open it and select Share in the top right. Enter the email "
                "address of each person and choose whether they can view or edit. People outside "
                "your workspace can be invited as guests. Guests can only see the notebooks shared "
                "with them. To stop sharing, open Share again and remove the person."),
    "export": ("Exporting notes",
               "You can export a notebook as PDF, Markdown or CSV. Open the notebook menu and "
               "select Export, then pick a format. Exports of more than 5,000 notes run in the "
               "background and arrive by email when they finish. CSV exports include the title, "
               "tags, author and last edited date of each note."),
    "sso": ("Single sign-on",
            "Single sign-on lets people log in with your identity provider. Tidewater supports "
            "Okta, Microsoft Entra ID and Google Workspace through SAML. An administrator turns "
            "it on under Settings, Security. Once it is on, password login is turned off for "
            "everyone except workspace owners."),
    "api-limits": ("API rate limits",
                   "The API allows a fixed number of requests per minute, which depends on your "
                   "plan. When you go over the limit the API returns status 429 with a Retry-After "
                   "header. Wait for the number of seconds in that header before you send the next "
                   "request. Bulk endpoints count as ten requests each."),
    "import": ("Importing notes",
               "You can import notes from Evernote export files and from folders of Markdown files. Open "
               "Settings, then Import, and choose the source. Imported notes keep their titles, tags and "
               "creation dates. Attachments over 50 MB are skipped and listed in the import report."),
    "permissions": ("Roles and permissions",
                    "Every workspace has four roles. Owners manage billing and can delete the workspace. "
                    "Admins manage members and security settings. Members create and edit notebooks. "
                    "Guests can only open notebooks that were shared with them and cannot create new ones."),
    "trash": ("Deleted notes and the trash",
              "A deleted note moves to the trash and stays there for 30 days. During that time anyone who "
              "could edit the note can restore it from the trash. After 30 days it is removed for good and "
              "cannot be recovered, even by support."),
    "integrations": ("Integrations",
                     "Tidewater connects to Slack and Jira. The Slack integration posts a message when a "
                     "notebook you follow changes. The Jira integration links a note to an issue and shows "
                     "the issue's status inside the note. An admin connects each integration under Settings, "
                     "Integrations."),
    "billing": ("Billing and invoices",
                "Invoices are issued on the first day of each month and emailed to the workspace owners. "
                "You can change plan at any time under Settings, Billing. Paying yearly instead of monthly "
                "gives a 15 percent discount. Seats added during a month are charged from the next invoice."),
    "two-factor": ("Two-factor authentication",
                   "Two-factor authentication adds a code from an authenticator app when you log in. Turn it "
                   "on under Settings, Security. Admins can require it for every member. If you lose your "
                   "device, use one of the ten recovery codes you were given when you turned it on."),
    "offline": ("Working offline",
                "The desktop and mobile apps keep a copy of your recent notebooks so you can read "
                "and edit without a connection. Changes sync when you are back online. If two "
                "people edit the same note offline, both versions are kept and you choose which "
                "to keep."),
}

TICKETS = {
    "T-1001": ("Export fails with ERR-4012",
               "Customer reported that CSV export stopped with error ERR-4012. Cause: the export "
               "included an attachment larger than 200 MB. Workaround: export without attachments, "
               "or remove the large attachment first. Fixed in release 8.4."),
    "T-1002": ("Login loop after turning on single sign-on",
               "After single sign-on was enabled, some people were sent back to the login page "
               "repeatedly. Cause: the clock on the identity provider was more than five minutes "
               "out. Fix: correct the server time on the identity provider and try again."),
    "T-1003": ("Sync conflict error ERR-2207 on mobile",
               "Mobile app showed ERR-2207 when syncing. Cause: the app was three versions behind. "
               "Fix: update the mobile app to the latest version, then pull to refresh."),
    "T-1004": ("Slack integration stopped posting, ERR-3301",
               "The Slack integration stopped posting messages and the log showed ERR-3301. Cause: the "
               "Slack authorization had expired after a workspace admin left. Fix: an admin reconnects "
               "Slack under Settings, Integrations."),
    "T-1005": ("Invoice shows the wrong seat count",
               "Customer said the invoice listed fewer seats than they have. Cause: seats added partway "
               "through a month are charged from the next invoice. No fix was needed; the following "
               "invoice was correct."),
    "T-1006": ("Notes missing after editing offline",
               "Customer reported notes missing after working offline. Cause: two people edited the same "
               "note offline, so a conflict copy was created. Fix: open the note's version list and choose "
               "which version to keep."),
}

PLANS = [  # plan, price per seat (USD per month), seat limit, storage, single sign-on, API requests per minute
    ("Free", 0, 3, "1 GB", "no", 60),
    ("Team", 12, 50, "100 GB", "no", 600),
    ("Enterprise", 30, 5000, "unlimited", "yes", 6000),
]

ROUTES = [
    (r"\b[A-Z]{2,}-\d+\b", "exact_lookup"),
    (r"\b(error|fail|fails|failed|failing|broken|loop|bug|workaround|stuck|missing|stopped|wrong)\b", "search_tickets"),
    (r"\b(plan|plans|price|pricing|cost|costs|seat|seats|storage|tier|upgrade|limit|limits)\b", "plan_lookup"),
]


def build():
    """Return (tools, brain) for the sample sources."""
    tools, brain, _ = build_sources()
    return tools, brain


def build_sources():
    """Return (tools, brain, retriever). The retriever is exposed so retrieval can be evaluated alone."""
    chunks = []
    for doc_id, (title, text) in DOCS.items():
        chunks += chunk_document(doc_id, text, "docs", title)
    for ticket_id, (title, text) in TICKETS.items():
        chunks += chunk_document(ticket_id, text, "tickets", title)
    retriever = HybridRetriever(chunks)

    connection = sqlite3.connect(":memory:", check_same_thread=False)
    connection.execute("CREATE TABLE plans (plan TEXT, price_per_seat_usd_per_month INTEGER, seat_limit INTEGER, "
                       "storage TEXT, single_sign_on TEXT, api_requests_per_minute INTEGER)")
    connection.executemany("INSERT INTO plans VALUES (?, ?, ?, ?, ?, ?)", PLANS)

    tools = [
        search_tool("search_docs", "Hybrid search over help articles. Use for how-to questions "
                    "and how a feature works.", retriever, "hybrid", "docs"),
        search_tool("search_tickets", "Hybrid search over resolved support tickets. Use for "
                    "errors, failures and their workarounds.", retriever, "hybrid", "tickets"),
        search_tool("exact_lookup", "Exact keyword search across everything. Use for error "
                    "codes, ticket numbers and other exact strings.", retriever, "keyword"),
        table_tool("plan_lookup", "Looks up plans, prices, seat limits, storage and API limits "
                   "in the plans table. Use for anything about what a plan costs or includes.",
                   connection, "plans", "plan"),
    ]
    return tools, RuleBrain(ROUTES, default="search_docs"), retriever


CASES = [
    {"question": "How do I share a notebook with someone outside my workspace?",
     "expect_status": "answered", "expect_docs": ["sharing"], "expect_in_answer": ["guests"]},
    {"question": "What does ERR-4012 mean?",
     "expect_status": "answered", "expect_docs": ["T-1001"], "expect_in_answer": ["200 MB"]},
    {"question": "How much does the Team plan cost per seat?",
     "expect_status": "answered", "expect_docs": ["plans:Team"], "expect_in_answer": ["12"]},
    {"question": "Which identity providers does single sign-on support?",
     "expect_status": "answered", "expect_docs": ["sso"], "expect_in_answer": ["Okta"]},
    {"question": "People are stuck in a login loop after we turned on single sign-on. What is the fix?",
     "expect_status": "answered", "expect_docs": ["T-1002"], "expect_in_answer": ["server time"]},
    {"question": "What happens when I go over the API rate limit?",
     "expect_status": "answered", "expect_docs": ["api-limits"], "expect_in_answer": ["429"]},
    {"question": "How many API requests per minute does the Enterprise plan allow?",
     "expect_status": "answered", "expect_docs": ["plans:Enterprise"], "expect_in_answer": ["6000"]},
    {"question": "Do you offer a discount for charities?",
     "expect_status": "abstained"},
    {"question": "Hello",
     "expect_status": "direct"},
]
