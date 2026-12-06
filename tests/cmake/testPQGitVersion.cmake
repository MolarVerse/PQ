# The version that .cmake/pqGitVersion.cmake takes from git has to be one that
# mstd::SemVer parses at compile time: "vMAJOR.MINOR.PATCH+HASH". On a release
# branch the version comes from the name of the branch.

find_package(Git REQUIRED)

function(git)
    execute_process(
        COMMAND
            "${GIT_EXECUTABLE}" -c user.name=pq -c user.email=pq@example.org
            -c commit.gpgsign=false -c tag.gpgsign=false ${ARGN}
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
        RESULT_VARIABLE result
        OUTPUT_QUIET
        ERROR_QUIET
    )
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "git ${ARGN} failed")
    endif()
endfunction()

function(version_of_checkout output_variable)
    # the version file reports the version through GIT_VERSION
    include("${PQ_GIT_VERSION_FILE}")
    set(${output_variable} "${GIT_VERSION}" PARENT_SCOPE)
endfunction()

function(assert_version expected_pattern)
    version_of_checkout(version)
    if(NOT version MATCHES "${expected_pattern}")
        message(
            FATAL_ERROR
            "version '${version}' does not match '${expected_pattern}'"
        )
    endif()
endfunction()

file(REMOVE_RECURSE "${GIT_VERSION_WORK_DIR}")
file(MAKE_DIRECTORY "${GIT_VERSION_WORK_DIR}")
set(PROJECT_SOURCE_DIR "${GIT_VERSION_WORK_DIR}")

git(init -q)
git(commit -q --allow-empty -m first)
git(tag -a v1.1.0 -m v1.1.0)
git(commit -q --allow-empty -m second)

# a branch like any other: the version after the tag
git(checkout -q -b feature/something)
assert_version("^v1\\.1\\.0\\+[0-9a-f]+$")

# a release branch: the version of the release, with the hash like any other
git(checkout -q -b release/v1.2.0)
assert_version("^v1\\.2\\.0\\+[0-9a-f]+$")

# a detached checkout, as the pull requests of the CI are: the name of the
# branch is in GITHUB_HEAD_REF
git(checkout -q --detach)
unset(ENV{GITHUB_HEAD_REF})
assert_version("^v1\\.1\\.0\\+[0-9a-f]+$")
set(ENV{GITHUB_HEAD_REF} "release/v1.2.0")
assert_version("^v1\\.2\\.0\\+[0-9a-f]+$")
unset(ENV{GITHUB_HEAD_REF})

file(REMOVE_RECURSE "${GIT_VERSION_WORK_DIR}")
