.. _releasesAndHotfixes:

#####################
Releases and Hotfixes
#####################

These steps use the GitHub website.

**************
Normal release
**************

#. Open **Actions** and select **Create Release PR**.
#. Click **Run workflow**. Choose ``main``, enter an unused version such as
   ``v1.2.3``, leave **restore** unchecked, then click **Run workflow** again.
#. Open the generated PR to ``main``. Link its issue, review and merge once
   checks pass. The release branch starts from ``dev``.

The version that PQ reports (banner, output file headers) is not stored in a
file: CMake takes the last ``vX.Y.Z`` tag (``git describe``), giving
``v1.1.0-<hash>``. The tag of a release is created when it is published, so on
the branch ``release/v1.2.0`` the version is taken from the branch name instead
and builds of the release PR report ``v1.2.0-<hash>``. CI checkouts of a pull
request are detached; there the branch name is read from ``GITHUB_HEAD_REF``
(``GITHUB_REF_NAME`` for a push). Other branches, including hotfix branches
(their version is in the PR title), report the last tag.

Without any reachable tag (a source archive, a clone without tags, no git) the
version is ``v0.0.0`` and CMake prints a warning at configure time; checks that
compare against the version, such as the removal of deprecated code, then do
not fire. A release branch does not need tags: its version comes from its name.

******
Hotfix
******

#. On **Code**, select ``main``. Use the branch dropdown to create
   ``hotfix/short-description`` from it.
#. Make the correction and add a fragment such as
   ``changes/user/bugfix.short-description.md``.
#. Open **New pull request** with **base** ``main`` and **compare** your hotfix
   branch. Title it ``Hotfix-X.Y.Z: short description``, where ``X.Y.Z`` is
   the latest release with the patch number raised by one. Link its issue,
   review and merge once checks pass.

Opening the PR starts **Release Lifecycle** automatically. It takes the
version from the title and rejects any other than the next patch. After merge,
publication waits for BUILD.

**************
Zenodo archive
**************

After publication, **Release Lifecycle** runs **Zenodo Archive**. It adds the
release source as a new version of the PQ record, so the DOI
``10.5281/zenodo.14185071`` always resolves to the latest release. Each version
also gets its own DOI. A release that is already on Zenodo is skipped, so
re-runs are safe.

To archive a missed release, open **Actions**, select **Zenodo Archive**, click
**Run workflow**, enter the version (for example ``v1.0.2``) and run it. Archive
missed releases from oldest to newest: Zenodo lists versions in upload order.

The job needs the repository secret ``ZENODO_TOKEN``, a Zenodo token of the
record owner with the scopes ``deposit:write`` and ``deposit:actions``. To try
it first, check **sandbox**, enter a record id from ``sandbox.zenodo.org`` and
add ``ZENODO_SANDBOX_TOKEN``. If the secret is missing, the job fails after the
GitHub release is published; add the secret and re-run the failed job.

************
Check a run
************

Open **Actions**, then **Release Lifecycle**. Fixing code on the PR branch
starts a new run. For temporary failures, use **Re-run failed jobs**.
Check the version and commit under **Releases** after success.

The **Run workflow** button requires write access and the workflow on ``main``.
Use :doc:`releaseCli` if the GitHub interface is unavailable.

.. toctree::
   :hidden:

   releaseCli
