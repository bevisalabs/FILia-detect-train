# Real-world JPEG steganography tools, for building EVALUATION data only (eval/stego_tools.py).
#
# Nothing built here is shipped with FILia, linked into it, or committed to git. The tools
# run at data-preparation time, inside this container, with --network=none, as a non-root
# user. GPL tools (Steghide, F5, JPHide) are fine to *run* for data generation; their output
# images are not covered by the GPL. See docs/EVALUATION.md §9.
#
# Reproducibility: the base image is pinned by digest, every apt package comes from a fixed
# snapshot.debian.org date, and every source archive is pinned by SHA-256 (the build fails on
# any mismatch). Go modules are verified against jsteg's go.sum (sum.golang.org).
#
#   docker build -t fdt-stego-gen:1 tools/stego-gen
#
# | tool        | version                       | licence                         | source pin            |
# |-------------|-------------------------------|---------------------------------|-----------------------|
# | Steghide    | 0.5.1 + Debian patches -15    | GPL-2.0-or-later                | Debian orig + debian  |
# | OutGuess    | 0.4 (+ Debian -2 build flags) | BSD-4-Clause (Niels Provos)     | Debian orig           |
# | F5          | Westfeld Java, git d08b5f8    | GPL-2.0 + IJG/Weeks encoder     | GitHub commit tarball |
# | JPHide/Seek | 0.3 (h3xx/jphs, git 33a11e1)  | GPL-3.0 (bundled IJG jpeg-8a)   | GitHub commit tarball |
# | jsteg       | v1.1.0 (lukechampine)         | MIT (+ Go BSD-3-Clause encoder) | GitHub tag tarball    |

ARG BASE=debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0

FROM ${BASE} AS base
ARG SNAPSHOT=20261214T204653Z
# all apt packages from one fixed snapshot date
RUN printf '%s\n' \
      'Types: deb' \
      "URIs: http://snapshot.debian.org/archive/debian/${SNAPSHOT}" \
      'Suites: trixie trixie-updates' \
      'Components: main' \
      'Check-Valid-Until: no' \
      'Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg' \
      '' \
      'Types: deb' \
      "URIs: http://snapshot.debian.org/archive/debian-security/${SNAPSHOT}" \
      'Suites: trixie-security' \
      'Components: main' \
      'Check-Valid-Until: no' \
      'Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg' \
      > /etc/apt/sources.list.d/debian.sources \
 && echo 'Acquire::Retries "5";' > /etc/apt/apt.conf.d/80retries

FROM base AS build
RUN apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
      build-essential autoconf automake libtool libtool-bin pkg-config ca-certificates curl \
      xz-utils patch libjpeg62-turbo-dev libmcrypt-dev libmhash-dev zlib1g-dev \
      golang-go default-jdk-headless >/dev/null
# fetch URL SHA256 FILE: download and verify; any mismatch fails the build
RUN printf '%s\n' '#!/bin/sh' 'set -eu' \
      'curl -fsSL --retry 5 -o "$3" "$1"' \
      'echo "$2  $3" | sha256sum -c -' > /usr/local/bin/fetch && chmod +x /usr/local/bin/fetch
WORKDIR /src
ARG DEB=http://snapshot.debian.org/archive/debian/20261214T204653Z/pool/main

# --- Steghide 0.5.1 (GPL-2.0-or-later), Debian patch set 0.5.1-15 -----------------------
RUN fetch $DEB/s/steghide/steghide_0.5.1.orig.tar.gz \
      78069b7cfe9d1f5348ae43f918f06f91d783c2b3ff25af021e6a312cf541b47b steghide.tgz \
 && fetch $DEB/s/steghide/steghide_0.5.1-15.debian.tar.xz \
      39bdb7287ac9ddd949da66f3a17ef3d7d38b4ad4911ad82e328437313db63289 steghide-deb.txz \
 && mkdir steghide && tar xzf steghide.tgz -C steghide --strip-components=1 \
 && tar xJf steghide-deb.txz -C steghide \
 && cd steghide && grep -v '^#' debian/patches/series | while read -r p; do \
      [ -n "$p" ] && patch -s -p1 < "debian/patches/$p"; done \
 && autoreconf -fi >/dev/null 2>&1 && ./configure -q --disable-nls --prefix=/opt/stego >/dev/null \
 && make -s -j"$(nproc)" >/dev/null 2>&1 && make -s install >/dev/null \
 && install -D -m644 COPYING /opt/stego/licences/steghide/COPYING

# --- OutGuess 0.4 (BSD-4-Clause), bundled jpeg-6b-steg, Debian build flags ---------------
RUN fetch $DEB/o/outguess/outguess_0.4.orig.tar.gz \
      1279b05f3bb5e8956c6eb424db247e773440898310c10dbf9571e7b6afae5d60 outguess.tgz \
 && mkdir outguess && tar xzf outguess.tgz -C outguess --strip-components=1 \
 && cd outguess && ./autogen.sh >/dev/null 2>&1 \
 && ./configure -q --prefix=/opt/stego --with-generic-jconfig >/dev/null \
 && make -s -j"$(nproc)" >/dev/null 2>&1 && make -s install >/dev/null \
 && install -D -m644 LICENSE /opt/stego/licences/outguess/LICENSE

# --- F5 (Westfeld, Java; GPL + IJG/Weeks encoder terms) ------------------------------------
# The repository also carries prebuilt .class files: deleted, everything is compiled here.
# Only Embed/Extract and what they use (james/Jpeg.java is a stale demo that does not compile).
# One patch: the encoder extends java.awt.Frame only to own a MediaTracker, and a Frame cannot
# be created without a display; a Canvas serves the same purpose headless. Coding is unchanged.
RUN fetch https://github.com/matthewgao/F5-steganography/archive/d08b5f83dd6794e4081dacaf92bae7ed2f6ea232.tar.gz \
      fc82ff165e2c2bcc64f53d1b338cfcec85e123d609df213774fc6bb7c8bd5a53 f5.tgz \
 && mkdir f5 && tar xzf f5.tgz -C f5 --strip-components=1 && cd f5 \
 && find . -name '*.class' -delete \
 && sed -i 's/^public class JpegEncoder extends Frame$/public class JpegEncoder extends java.awt.Canvas/' \
      james/JpegEncoder.java \
 && grep -q 'class JpegEncoder extends java.awt.Canvas' james/JpegEncoder.java \
 && mkdir -p /opt/stego/f5 \
 && javac -nowarn -encoding ISO-8859-1 \
      --add-exports java.base/sun.security.provider=ALL-UNNAMED \
      -sourcepath . -d /opt/stego/f5 Embed.java Extract.java \
 && test -f /opt/stego/f5/Embed.class && test -f /opt/stego/f5/Extract.class \
 && install -D -m644 license.txt /opt/stego/licences/f5/license.txt \
 && install -D -m644 gpl.txt /opt/stego/licences/f5/gpl.txt \
 && install -D -m644 james/license.txt /opt/stego/licences/f5/james-license.txt

# --- JPHide / JPSeek 0.3 (GPL-3.0), linked statically against its bundled IJG jpeg-8a ------
RUN fetch https://github.com/h3xx/jphs/archive/33a11e1bad146f5e9c0d3fe6475812a1cedb9b7e.tar.gz \
      12c77e34e5d3c2847f3994abf2cf50d45e6bbc973b71638f5d22ee915d803c1e jphs.tgz \
 && mkdir jphs && tar xzf jphs.tgz -C jphs --strip-components=1 && cd jphs/jpeg-8a \
 && CFLAGS='-O2 -std=gnu89' ./configure -q --disable-shared --enable-static \
      --build="$(gcc -dumpmachine)" >/dev/null && make -s -j"$(nproc)" libjpeg.la >/dev/null 2>&1 \
 && cd .. && for p in jphide jpseek; do \
      gcc -O2 -std=gnu89 -Wno-implicit-function-declaration -Wno-incompatible-pointer-types \
        -I./jpeg-8a -o $p $p.c bf.c jpeg-8a/.libs/libjpeg.a || exit 1; done \
 && install -m755 jphide jpseek /opt/stego/bin/ \
 && install -D -m644 COPYING /opt/stego/licences/jphs/COPYING \
 && install -D -m644 jpeg-8a/README /opt/stego/licences/jphs/jpeg-8a-README

# --- jsteg v1.1.0 (MIT), plus jsteg-cover (same encoder, no payload: matched covers) -------
COPY jsteg-cover.go /src/jsteg-cover.go
RUN fetch https://github.com/lukechampine/jsteg/archive/refs/tags/v1.1.0.tar.gz \
      7a3cd00050a27583ae6935c5018fb9e8d54bdf39ee2a3d8eedcb9a61b2ba4529 jsteg.tgz \
 && mkdir jsteg && tar xzf jsteg.tgz -C jsteg --strip-components=1 && cd jsteg \
 && mkdir -p cmd/jsteg-cover && cp /src/jsteg-cover.go cmd/jsteg-cover/main.go \
 && export GOPATH=/tmp/go GOCACHE=/tmp/gocache GOTOOLCHAIN=local GOFLAGS=-mod=readonly \
           CGO_ENABLED=0 GOPROXY=https://proxy.golang.org GOSUMDB=sum.golang.org \
 && go build -trimpath -o /opt/stego/bin/jsteg ./cmd/jsteg \
 && go build -trimpath -o /opt/stego/bin/jsteg-cover ./cmd/jsteg-cover \
 && install -D -m644 LICENSE /opt/stego/licences/jsteg/LICENSE \
 && install -D -m644 go_LICENSE /opt/stego/licences/jsteg/go_LICENSE

FROM base AS runtime
RUN apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
      libjpeg62-turbo libjpeg-turbo-progs libmcrypt4 libmhash2 zlib1g libstdc++6 \
      default-jre-headless >/dev/null \
 && rm -rf /var/lib/apt/lists/* \
 && useradd -r -u 10001 -M -d /nonexistent -s /usr/sbin/nologin stego
COPY --from=build /opt/stego /opt/stego
COPY stego-run /usr/local/bin/stego-run
COPY versions.tsv /opt/stego/versions.tsv
ENV PATH=/opt/stego/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    JAVA_TOOL_OPTIONS="-Djava.awt.headless=true -Xmx768m -XX:-UsePerfData"
USER 10001:10001
WORKDIR /tmp
ENTRYPOINT ["/usr/local/bin/stego-run"]
