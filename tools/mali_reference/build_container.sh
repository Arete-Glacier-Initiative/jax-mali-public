#!/usr/bin/env bash
# Build a reference build's container from source, at the pins settings.sh holds for it. One
# recipe builds every build: Albany's own container files, fetched from github.com/sandialabs/Albany
# at their pinned commits rather than copied, base included.
#
#   1. tools/containers/gcc-serial (Ubuntu's compilers, MPI and libraries, and Trilinos at its pin)
#      on Ubuntu pinned by digest, through a BuildKit named context that takes the place of the
#      file's floating FROM. Its apt-get steps install from Ubuntu's own archive, as the file does.
#   2. tools/containers/mali-gcc-serial (Albany, Scorpio, MALI and COMPASS) on gcc-serial.
#
# The build options are pins too. Where Albany's mali-gcc-serial lacks one, the recipe extends the
# fetched file, each edit checked to land once and marked in the file it edits:
#   ALBANY_SHARED_LIBS  ON: Albany as shared libraries (do-cmake-albany.sh: BUILD_SHARED_LIBS,
#                       Albany_BUILD_STATIC_EXE off, the install's run path from its link path).
#   ALBANY_SLFAD_SIZE   N: Albany's FAD types as SLFad of size N (do-cmake-albany.sh: ENABLE_FAD_TYPE,
#                       ENABLE_TAN_FAD_TYPE, ENABLE_HES_VEC_FAD_TYPE, ALBANY_SLFAD_SIZE,
#                       ALBANY_TAN_SLFAD_SIZE, ALBANY_HES_VEC_SLFAD_SIZE); none keeps Albany's.
#   MALI_FASTISOSTASY   true: MALI built with FastIsostasy beside the sea-level model (the
#                       Dockerfile's submodule step takes FastIsostasy and fesm-utils at the commits
#                       MALI records; do-make-mali.sh passes FASTISOSTASY=true, and builds MALI's
#                       fastisostasy_lib target alone first, since its Makefile lists it beside
#                       sea_level_model, whose link reads its libraries, without the dependency).
#
# Every build argument of every file is a pin: a file declaring an argument no pin sets is
# refused, so none takes a default, and the Dockerfile frontend is pinned by digest. Another
# version is built by changing the pins, in settings.sh or the environment. Each stage is checked
# as it lands: the Ubuntu layer under gcc-serial is the pinned image's, and the container's MALI
# is the pinned commit. The last line printed is the container's image ID; runs with it pass that
# ID as MALI_REFERENCE_DIGEST.
#
# Run on a host with Docker and BuildKit (hours of compilation; the README gives its needs):
#   build_container.sh <build> <image name>
# The intermediate image is <image name>-gcc-serial.

set -euo pipefail

BUILD="${1:?build: a MALI commit settings.sh names (fab1754df3, ff9d3cc150)}"
IMAGE="${2:?the name to give the built image}"
HERE="$(cd "$(dirname "$0")" && pwd)"
export MALI_REFERENCE_BUILD="$BUILD"
# shellcheck source=settings.sh
source "$HERE/settings.sh"
export DOCKER_BUILDKIT=1

echo "build $BUILD, pins:"
for name in $MALI_REFERENCE_PINS; do
    var="MALI_REFERENCE_PIN_$name"
    [ -n "${!var:-}" ] || { echo "build_container.sh: pin $name is not set" >&2; exit 2; }
    echo "  $name=${!var}"
done

pin() {
    local var="MALI_REFERENCE_PIN_$1"
    printf %s "${!var}"
}

# Refuse a Dockerfile declaring a build argument outside the given ones (TARGETARCH follows the
# pinned platform).
covered() {
    local file=$1 arg
    shift
    for arg in $(sed -n 's/^ARG[[:space:]]\{1,\}\([A-Za-z_][A-Za-z0-9_]*\).*/\1/p' "$file" | sort -u); do
        case " $* TARGETARCH " in
            *" $arg "*) ;;
            *)
                echo "build_container.sh: $file declares ARG $arg, which no pin sets" >&2
                exit 2
                ;;
        esac
    done
}

build() {
    docker build --progress=plain --platform "$(pin PLATFORM)" \
        --build-arg BUILDKIT_SYNTAX="$(pin FRONTEND)" "$@"
}

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# Copy Albany's tools/containers/<directory> at <commit> to $WORK/<directory>.
albany_files() {
    local commit=$1 directory=$2 repo="$WORK/albany_$1"
    if [ ! -d "$repo" ]; then
        git init -q "$repo"
        git -C "$repo" remote add origin https://github.com/sandialabs/Albany
        git -C "$repo" fetch -q --depth 1 --filter=blob:none origin "$commit"
        if [ "$(git -C "$repo" rev-parse FETCH_HEAD)" != "$commit" ]; then
            echo "build_container.sh: Albany fetched is not $commit" >&2
            exit 3
        fi
    fi
    git -C "$repo" checkout -q FETCH_HEAD -- "tools/containers/$directory"
    cp -r "$repo/tools/containers/$directory" "$WORK/$directory"
}

first_layer() {
    docker image inspect -f '{{index .RootFS.Layers 0}}' "$1"
}

# Replace the one line of <file> that is <line> exactly with <text> (newlines as \n), and refuse a
# file in which it is not exactly one line.
edit_line() {
    local file=$1 line=$2 text=$3 n
    n=$(grep -cxF -- "$line" "$file" || true)
    if [ "$n" != 1 ]; then
        echo "build_container.sh: '$line' is on $n lines of $file, not one" >&2
        exit 4
    fi
    LINE="$line" TEXT="$text" python3 -c '
import os, sys
path = sys.argv[1]
lines = open(path).read().split("\n")
i = lines.index(os.environ["LINE"])
lines[i:i + 1] = os.environ["TEXT"].split("\n")
open(path, "w").write("\n".join(lines))
' "$file"
}

MARK="# build option (tools/mali_reference/build_container.sh)"

# Albany's mali-gcc-serial, extended by the build options the pins select.
extend_mali_gcc_serial() {
    local dir=$1 cmake=$1/do-cmake-albany.sh make=$1/do-make-mali.sh docker=$1/Dockerfile
    local options="" marks="" size
    case "$(pin ALBANY_SHARED_LIBS)" in
        OFF) ;;
        ON)
            marks+="$MARK: ALBANY_SHARED_LIBS=ON\n"
            options+="  -D BUILD_SHARED_LIBS:BOOL=ON \\\\\n"
            options+="  -D Albany_BUILD_STATIC_EXE:BOOL=OFF \\\\\n"
            options+="  -D CMAKE_INSTALL_RPATH_USE_LINK_PATH=ON \\\\\n"
            ;;
        *) echo "build_container.sh: ALBANY_SHARED_LIBS is ON or OFF" >&2; exit 2 ;;
    esac
    size=$(pin ALBANY_SLFAD_SIZE)
    case "$size" in
        none) ;;
        *[!0-9]*) echo "build_container.sh: ALBANY_SLFAD_SIZE is none or a size" >&2; exit 2 ;;
        *)
            marks+="$MARK: ALBANY_SLFAD_SIZE=$size\n"
            options+="  -D ENABLE_FAD_TYPE:STRING=\"SLFad\" \\\\\n"
            options+="  -D ENABLE_TAN_FAD_TYPE:STRING=\"SLFad\" \\\\\n"
            options+="  -D ENABLE_HES_VEC_FAD_TYPE:STRING=\"SLFad\" \\\\\n"
            options+="  -D ALBANY_SLFAD_SIZE=$size \\\\\n"
            options+="  -D ALBANY_TAN_SLFAD_SIZE=$size \\\\\n"
            options+="  -D ALBANY_HES_VEC_SLFAD_SIZE=$size \\\\\n"
            ;;
    esac
    if [ -n "$options" ]; then
        # the marks go above the command, since a comment inside its continued lines would end it
        edit_line "$cmake" 'cmake \' "$(printf '%b' "$marks")"$'\ncmake \\'
        edit_line "$cmake" '  ${SRC_DIR}' "$(printf '%b' "$options")"$'\n  ${SRC_DIR}'
    fi
    case "$(pin MALI_FASTISOSTASY)" in
        false) ;;
        true)
            local sub=components/mpas-albany-landice/src
            edit_line "$docker" \
                "    git submodule sync -- $sub/SeaLevelModel && \\" \
                "    git submodule sync -- $sub/SeaLevelModel $sub/FastIsostasy $sub/fesm-utils && \\"
            edit_line "$docker" \
                "    git submodule update --init --recursive $sub/SeaLevelModel && \\" \
                "    git submodule update --init --recursive $sub/SeaLevelModel $sub/FastIsostasy $sub/fesm-utils && \\"
            edit_line "$docker" \
                "    test -e $sub/SeaLevelModel" \
                "    test -e $sub/SeaLevelModel/.git && test -e $sub/FastIsostasy/.git && test -e $sub/fesm-utils/.git"
            edit_line "$make" 'ARCH=$(uname -m)' \
                "$MARK: MALI_FASTISOSTASY=true"$'\n''(cd src && make fastisostasy_lib FASTISOSTASY=true)'$'\n\n''ARCH=$(uname -m)'
            local n
            n=$(grep -cx '    SLM=true \\' "$make" || true)
            [ "$n" = 2 ] || { echo "build_container.sh: SLM=true is on $n lines of $make, not two" >&2; exit 4; }
            sed -i 's/^    SLM=true \\$/    SLM=true \\\n    FASTISOSTASY=true \\/' "$make"
            ;;
        *) echo "build_container.sh: MALI_FASTISOSTASY is true or false" >&2; exit 2 ;;
    esac
}

# the pinned Ubuntu, local so that its first layer can be read
docker pull -q --platform "$(pin PLATFORM)" "$(pin UBUNTU_IMAGE)" > /dev/null

albany_files "$(pin GCC_SERIAL_FILE)" gcc-serial
covered "$WORK/gcc-serial/Dockerfile" TRILINOS_COMMIT
# BuildKit matches a named context by the FROM image's short name: without docker.io/, library/
# and a :latest tag
from=$(sed -n 's/^FROM[[:space:]]\{1,\}\([^[:space:]]*\).*/\1/p' "$WORK/gcc-serial/Dockerfile")
[ "$(echo "$from" | wc -l)" = 1 ] || { echo "build_container.sh: gcc-serial has more than one FROM" >&2; exit 4; }
from=${from#docker.io/}
from=${from#library/}
from=${from%:latest}
build -t "$IMAGE-gcc-serial" \
    --build-context "$from=docker-image://$(pin UBUNTU_IMAGE)" \
    --build-arg TRILINOS_COMMIT="$(pin TRILINOS)" \
    "$WORK/gcc-serial"
if [ "$(first_layer "$IMAGE-gcc-serial")" != "$(first_layer "$(pin UBUNTU_IMAGE)")" ]; then
    echo "build_container.sh: gcc-serial was not built on the pinned Ubuntu" >&2
    exit 4
fi

albany_files "$(pin MALI_GCC_SERIAL_FILE)" mali-gcc-serial
cp -r "$WORK/mali-gcc-serial" "$WORK/mali-gcc-serial.albany"
extend_mali_gcc_serial "$WORK/mali-gcc-serial"
echo "mali-gcc-serial as the build options extend it:"
diff -ru "$WORK/mali-gcc-serial.albany" "$WORK/mali-gcc-serial" || true
covered "$WORK/mali-gcc-serial/Dockerfile" BASE_IMAGE ALBANY_COMMIT SCORPIO_COMMIT MALI_ORG \
    MALI_COMMIT MINIFORGE_VERSION MINIFORGE_SHA256_X86_64 MINIFORGE_SHA256_AARCH64 \
    COMPASS_ORG COMPASS_COMMIT RUN_FULL_INTEGRATION_TESTS
build -t "$IMAGE" \
    --build-arg BASE_IMAGE="$IMAGE-gcc-serial" \
    --build-arg ALBANY_COMMIT="$(pin ALBANY)" \
    --build-arg SCORPIO_COMMIT="$(pin SCORPIO)" \
    --build-arg MALI_ORG="$(pin MALI_ORG)" \
    --build-arg MALI_COMMIT="$(pin MALI)" \
    --build-arg MINIFORGE_VERSION="$(pin MINIFORGE)" \
    --build-arg MINIFORGE_SHA256_X86_64="$(pin MINIFORGE_SHA256_X86_64)" \
    --build-arg MINIFORGE_SHA256_AARCH64="$(pin MINIFORGE_SHA256_AARCH64)" \
    --build-arg COMPASS_ORG="$(pin COMPASS_ORG)" \
    --build-arg COMPASS_COMMIT="$(pin COMPASS)" \
    --build-arg RUN_FULL_INTEGRATION_TESTS=false \
    "$WORK/mali-gcc-serial"

held=$(docker run --rm --user runner --entrypoint git "$IMAGE" -C "$MALI_REFERENCE_SOURCE" rev-parse HEAD)
if [ "$held" != "$(pin MALI)" ]; then
    echo "build_container.sh: the container's MALI is $held, not $(pin MALI)" >&2
    exit 4
fi
echo "MALI $held in $IMAGE"
docker image inspect -f '{{.Id}}' "$IMAGE"
