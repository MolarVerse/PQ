.. _pqbot:

######
PQ Bot
######

PQ Bot reviews pull requests. It reads the diff and posts comments on changed lines. It never approves, requests
changes or pushes code.

************
Get a review
************

You do nothing: the bot reviews a pull request once, when you open it or mark a draft as ready.

For another review, for example after new commits, start a comment line on the pull request with:

.. code-block:: text

    @pq-bot

Text after it is allowed and ignored. ``/pq-bot`` works too. GitHub may not offer ``@pq-bot`` in its
autocomplete list; type it anyway.

The answer is one review from the ``pq-bot`` account: a short summary and at most eight comments on lines the
pull request added. Treat it as a second pair of eyes. It does not count as an approval and does not replace a
human review.

******
Limits
******

- The bot works only for people with write access to the repository. Pull requests and comments from other
  people get no answer.
- New commits do not start a review; ask with a comment.
- Draft pull requests and pull requests opened by bots are not reviewed.
- The pull request must be open and change at most 100 files and 200,000 characters of diff.
- The bot sees only the diff, not the rest of the code. It can miss a problem that needs more context, and it
  can be wrong.
- Files without a text diff (binary or very large files) are not reviewed.
- A command inside a quote or a code block is ignored.
- If you push while the bot is working, it posts no review. Ask again.
- The bot runs only while the repository is public.

*****
Setup
*****

An administrator sets these once under *Settings → Secrets and variables → Actions*:

.. list-table::
    :header-rows: 1
    :widths: 30 15 55

    * - Name
      - Kind
      - What it is
    * - ``PQ_BOT_MODEL``
      - variable
      - The model that reviews, as ``provider/model``, for example ``opencode-go/claude-haiku-5-5``.
    * - ``OPENCODE_API_KEY``
      - secret
      - The key that pays for the model.
    * - ``PQ_BOT_APP_ID``, ``PQ_BOT_PRIVATE_KEY``
      - secrets
      - The GitHub App ``pq-bot`` that posts the review.

Change the model with:

.. code-block:: bash

    gh variable set PQ_BOT_MODEL --repo MolarVerse/PQ --body "provider/model"

``opencode models`` lists the names. The new model is used for the next review.

Automatic reviews use the workflow and script of the branch the pull request targets. Reviews asked for in a
comment use ``main``, so a change on ``dev`` reaches them with the next release.

*********************
If there is no review
*********************

.. list-table::
    :header-rows: 1
    :widths: 40 60

    * - What you see
      - What to do
    * - Nothing happens.
      - Check that the comment line starts with ``@pq-bot`` and that you have write access. The *Actions* tab
        shows a *PQ Bot* run for every pull request and comment; a skipped run means there was nothing to do.
    * - *PQ Bot did not review this pull request.*
      - The comment gives the reason, for example a diff above the limits or a missing ``PQ_BOT_MODEL``.
    * - *PQ Bot could not finish the review.*
      - The model failed or gave an answer the bot could not use. Open the linked run log, then ask again. If it
        keeps failing, check that the model in ``PQ_BOT_MODEL`` still exists.

************
How it works
************

The workflow ``.github/workflows/pq-bot.yml`` starts when a pull request is opened or marked ready, and on every
pull request comment that mentions the bot. It runs the code of the target branch and never checks out the code of
the pull request.
``scripts/pq_bot_review.py`` checks the command and the write access and collects the diff. OpenCode then runs the
agent ``.opencode/agents/pq-reviewer.md``, which may not use any tool, with the diff as its only input. The
script keeps only comments on added lines and posts them.

The model step has no GitHub write access: the token of the ``pq-bot`` App is created after the model has
finished. Pull request text is untrusted input, so keep it that way when you change the workflow.
