#!/bin/sh
set -eu
export WANT_AUTOCONF=2.71
(cd ../src && autoreconf -fi)
export PATH="$PATH:/bin"
export HOME="$(cd ..; pwd)/tmp"
export TMPDIR="$HOME"
export CC='compile cl.exe' CXX='compile cl.exe' CCAS=clang.exe
export ASMFLAGS='-c --target=x86_64-pc-windows-msvc'
export CFLAGS='-Xcompiler -nologo -Xcompiler -utf-8 -Xcompiler -MP -Xcompiler -MD -Xcompiler -O2 -Xcompiler -Oi -Xcompiler -Gy'
export LDFLAGS='-Xlinker -Xlinker -Xlinker -machine:x64 -Xlinker -Xlinker -Xlinker -nologo -Xlinker -Xlinker -Xlinker -INCREMENTAL:NO -Xlinker -Xlinker -OPT:REF -Xlinker -Xlinker -OPT:ICF'
/bin/sh ../src/configure --build=x86_64-pc-mingw32 ABI=64 ac_cv_func_memset=yes gmp_cv_asm_w32=.word gmp_cv_check_libm_for_build=no gmp_cv_prog_exeext_for_build=.exe ac_cv_prog_ac_ct_STRIP=: gl_cv_double_slash_root=yes ac_cv_func_memmove=yes --disable-silent-rules --enable-shared --disable-static --with-readline=no --enable-fat --prefix="$(cd ..; pwd)/dist"

make -j8 gmp.h fac_table.h sieve_table.h fib_table.h mpn/fib_table.c mp_bases.h mpn/mp_bases.c trialdivtab.h mpn/jacobitab.h mpn/perfsqr.h
