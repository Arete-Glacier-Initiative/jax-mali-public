# The MALI reference's settings, sourced by the harness's scripts.
#
# MALI_REFERENCE_BUILD names a build by its MALI commit. Every build is one recipe
# (build_container.sh): Albany's own container files, base included, with MALI, Albany and COMPASS
# in every build, and the build's settings are the recipe's pins. Every setting already in the
# environment is kept, so a run selects another build, container, root or pin without an edit.
#
#   fab1754df3  the build of hist_08's banks and COMPASS's bundles. The default.
#   ff9d3cc150  the build of the authored fixtures' banks: Albany as
#               shared libraries with SLFad size 24, and MALI with FastIsostasy.
#
# The pins (MALI_REFERENCE_PIN_<name> for each name in MALI_REFERENCE_PINS) are the platform, the
# Dockerfile frontend, the Ubuntu image gcc-serial builds on, the commits of Albany's two container
# files, of Trilinos, Albany, Scorpio, MALI and COMPASS, Miniforge's release and checksums, and the
# build options. apt installs from Ubuntu's own archive, as Albany's files do. Another version is built by
# changing the pins. A run records the build, the MALI commit its container holds, and the pins
# (mali_reference_provenance; run_staged.sh writes it beside the run, harvest_bundle.py into the
# bundle). run_case.sh and run_staged.sh refuse a container whose MALI is not the build's commit.

: "${MALI_REFERENCE_BUILD:=fab1754df3}"
MALI_REFERENCE_RECIPE=albany
MALI_REFERENCE_PINS="PLATFORM FRONTEND UBUNTU_IMAGE GCC_SERIAL_FILE TRILINOS
    MALI_GCC_SERIAL_FILE ALBANY SCORPIO MALI_ORG MALI MINIFORGE MINIFORGE_SHA256_X86_64
    MINIFORGE_SHA256_AARCH64 COMPASS_ORG COMPASS ALBANY_SHARED_LIBS ALBANY_SLFAD_SIZE
    MALI_FASTISOSTASY"
: "${MALI_REFERENCE_PIN_PLATFORM:=linux/amd64}"
: "${MALI_REFERENCE_PIN_FRONTEND:=docker.io/docker/dockerfile@sha256:9ba7531bd80fb0a858632727cf7a112fbfd19b17e94c4e84ced81e24ef1a0dbc}"
case "$MALI_REFERENCE_BUILD" in
    fab1754df3)
        # The image its banks were made with; a rebuilt container's runs pass their own ID.
        : "${MALI_REFERENCE_DIGEST:=sha256:4169d20cd39f08d0c85765f3b2eec92c3fbe4a0b6af2e39371df43cc617611a2}"
        # noble-20260324, whose amd64 layer is the first of Sandia's gcc-serial base
        # (ghcr.io/sandialabs/albany@sha256:63bcb0fb55797d7dc7cadbb31d1dbfc1b7c329048c5e78502b3a54181b309498)
        : "${MALI_REFERENCE_PIN_UBUNTU_IMAGE:=docker.io/library/ubuntu@sha256:84e77dee7d1bc93fb029a45e3c6cb9d8aa4831ccfcc7103d36e876938d28895b}"
        : "${MALI_REFERENCE_PIN_GCC_SERIAL_FILE:=94618f89779a940d7c5cabf251c288dda88ecd82}"
        : "${MALI_REFERENCE_PIN_TRILINOS:=b3fa71fbda4e063bd2fd937d3eb17d32b05afc1c}"
        : "${MALI_REFERENCE_PIN_MALI_GCC_SERIAL_FILE:=ef0b4738ec11bb7be42bc12a317709045d4cbc20}"
        : "${MALI_REFERENCE_PIN_ALBANY:=94618f89779a940d7c5cabf251c288dda88ecd82}"
        : "${MALI_REFERENCE_PIN_SCORPIO:=6d4f2f3d4a0cc86dc166bf2031bb940b971b362a}"
        : "${MALI_REFERENCE_PIN_MALI_ORG:=MALI-Dev}"
        : "${MALI_REFERENCE_PIN_MALI:=fab1754df3178bc8a1439b3ba65e0a268060152e}"
        : "${MALI_REFERENCE_PIN_ALBANY_SHARED_LIBS:=OFF}"
        : "${MALI_REFERENCE_PIN_ALBANY_SLFAD_SIZE:=none}"
        : "${MALI_REFERENCE_PIN_MALI_FASTISOSTASY:=false}"
        ;;
    ff9d3cc150)
        : "${MALI_REFERENCE_DIGEST:=}"
        # noble-20260930.1, whose amd64 layer is the first of Sandia's gcc-serial base
        # (ghcr.io/sandialabs/albany@sha256:c58099621217c348739e56290daf0a795d98105881fa4d5d0d24f0596a5b21ed,
        # built from gcc-serial's steps at the pinned file)
        : "${MALI_REFERENCE_PIN_UBUNTU_IMAGE:=docker.io/library/ubuntu@sha256:a2d43bffc46670d7108bb3c0468c67c5557c4c92e83e1e34cbff1322ad1b94dc}"
        : "${MALI_REFERENCE_PIN_GCC_SERIAL_FILE:=94618f89779a940d7c5cabf251c288dda88ecd82}"
        : "${MALI_REFERENCE_PIN_TRILINOS:=3c043582e12944ec4758738069e9e8439eab1266}"
        : "${MALI_REFERENCE_PIN_MALI_GCC_SERIAL_FILE:=ef0b4738ec11bb7be42bc12a317709045d4cbc20}"
        : "${MALI_REFERENCE_PIN_ALBANY:=dfe1ca372c239c27a8d390476aa6bcb4863015fa}"
        : "${MALI_REFERENCE_PIN_SCORPIO:=0ccd7b061ed8dd873f31eda83516d4fcfd0d4f49}"
        : "${MALI_REFERENCE_PIN_MALI_ORG:=MALI-Dev}"
        : "${MALI_REFERENCE_PIN_MALI:=ff9d3cc150140156ae3bf6023314bc6b0a83b945}"
        : "${MALI_REFERENCE_PIN_ALBANY_SHARED_LIBS:=ON}"
        : "${MALI_REFERENCE_PIN_ALBANY_SLFAD_SIZE:=24}"
        : "${MALI_REFERENCE_PIN_MALI_FASTISOSTASY:=true}"
        ;;
    *)
        echo "settings.sh: unknown MALI_REFERENCE_BUILD '$MALI_REFERENCE_BUILD'" >&2
        return 2 2>/dev/null || exit 2
        ;;
esac
# COMPASS in every build: MPAS-Dev's commit before its deployment left conda/ for deploy.py, which
# Albany's mali-gcc-serial file runs (conda/configure_compass_env.py), with the Miniforge it was
# built with
: "${MALI_REFERENCE_PIN_MINIFORGE:=26.1.1-3}"
: "${MALI_REFERENCE_PIN_MINIFORGE_SHA256_X86_64:=b25b828b702df4dd2a6d24d4eb56cfa912471dd8e3342cde2c3d86fe3dc2d870}"
: "${MALI_REFERENCE_PIN_MINIFORGE_SHA256_AARCH64:=83280e4ee71a5bd547d6b318f96e9ababe1054911ff6cc2b8801ce5493fe67e5}"
: "${MALI_REFERENCE_PIN_COMPASS_ORG:=MPAS-Dev}"
: "${MALI_REFERENCE_PIN_COMPASS:=0e2066c6142d1cf1dfd1a70f387fd13a4e3f4cfa}"
: "${MALI_REFERENCE_COMPASS_VERSION:=1.9.0-alpha.2}"
: "${MALI_REFERENCE_MALI_COMMIT:=$MALI_REFERENCE_PIN_MALI}"
: "${MALI_REFERENCE_ALBANY_COMMIT:=$MALI_REFERENCE_PIN_ALBANY}"

# COMPASS, which stages the cases, in the build's container
: "${MALI_REFERENCE_CONDA:=/home/runner/miniforge/etc/profile.d/conda.sh}"
: "${MALI_REFERENCE_COMPASS_ENV:=dev_compass_$MALI_REFERENCE_COMPASS_VERSION}"
: "${MALI_REFERENCE_COMPASS_CFG:=/home/runner/compass-container.cfg}"

# the build inside its container
: "${MALI_REFERENCE_SOURCE:=/software/mali/source}"
: "${MALI_REFERENCE_MODEL:=$MALI_REFERENCE_SOURCE/components/mpas-albany-landice/landice_model}"

# where a run's work and its harvested bundles go
: "${MALI_REFERENCE_WORK_ROOT:=/home/runner/harvest/work}"
: "${MALI_REFERENCE_BUNDLE_ROOT:=/home/runner/harvest/bundles}"


export MALI_REFERENCE_BUILD MALI_REFERENCE_DIGEST MALI_REFERENCE_MALI_COMMIT \
    MALI_REFERENCE_ALBANY_COMMIT MALI_REFERENCE_RECIPE MALI_REFERENCE_PINS \
    MALI_REFERENCE_COMPASS_VERSION MALI_REFERENCE_CONDA MALI_REFERENCE_COMPASS_ENV \
    MALI_REFERENCE_COMPASS_CFG MALI_REFERENCE_SOURCE MALI_REFERENCE_MODEL \
    MALI_REFERENCE_WORK_ROOT MALI_REFERENCE_BUNDLE_ROOT
for _pin in $MALI_REFERENCE_PINS; do
    export "MALI_REFERENCE_PIN_$_pin"
done
unset _pin

# Refuse a container whose MALI source is not the build's commit.
mali_reference_check_build() {
    local have
    have=$(git -C "$MALI_REFERENCE_SOURCE" rev-parse HEAD 2>/dev/null) || {
        echo "settings.sh: no MALI commit readable at $MALI_REFERENCE_SOURCE" >&2
        return 3
    }
    if [ "$have" != "$MALI_REFERENCE_MALI_COMMIT" ]; then
        echo "settings.sh: MALI at $MALI_REFERENCE_SOURCE is $have, not the build's" \
            "$MALI_REFERENCE_MALI_COMMIT" >&2
        return 3
    fi
    echo "MALI $have (build $MALI_REFERENCE_BUILD, image $MALI_REFERENCE_DIGEST)"
}

# Print a run's provenance as JSON: the build, its container's image digest (the caller passes the
# running container's as MALI_REFERENCE_DIGEST), the MALI commit the container holds, and the
# recipe's pins.
mali_reference_provenance() {
    MALI_REFERENCE_HELD_COMMIT=$(git -C "$MALI_REFERENCE_SOURCE" rev-parse HEAD 2>/dev/null) \
        python3 -c '
import json, os
e = os.environ
print(json.dumps({
    "build": e["MALI_REFERENCE_BUILD"],
    "image_digest": e["MALI_REFERENCE_DIGEST"],
    "mali_commit": e["MALI_REFERENCE_HELD_COMMIT"],
    "build_mali_commit": e["MALI_REFERENCE_MALI_COMMIT"],
    "albany_commit": e["MALI_REFERENCE_ALBANY_COMMIT"],
    "recipe": e["MALI_REFERENCE_RECIPE"],
    "pins": {p: e["MALI_REFERENCE_PIN_" + p] for p in e["MALI_REFERENCE_PINS"].split()},
}, indent=2))'
}
