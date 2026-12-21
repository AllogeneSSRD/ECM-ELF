// Standalone GWNUM 31.6 hot-chain probe. Generate fixtures with brent_gw_roots.py.
// All operands stay in a single thread. Only the recurrence is timed.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <gwnum.h>

namespace {
gwhandle gw;
struct Point {
    gwnum x = gwalloc(&gw), y = gwalloc(&gw), z = gwalloc(&gw), t = gwalloc(&gw);
};

void read_value(gwnum out, std::vector<uint32_t>& words) {
    if (fread(words.data(), 4, words.size(), stdin) != words.size()) std::exit(2);
    binarytogw(&gw, words.data(), static_cast<uint32_t>(words.size()), out);
}

// A saved Montgomery u can be lifted to a twisted model with non-unitary a.
void add(Point p, Point q, gwnum d, gwnum a, Point work) {
    auto [e, h, f, g] = work;
    constexpr int next = GWMUL_STARTNEXTFFT;
    gwmulmuladd5(&gw,p.x,q.y,p.y,q.x,e,GWMUL_FFT_S1234|next);
    if (a) gwmul3(&gw,p.x,a,p.x,GWMUL_FFT_S2|next);
    gwmulmulsub5(&gw,p.y,q.y,p.x,q.x,h,next);
    gwmul3(&gw,p.t,d,p.t,GWMUL_FFT_S2|next);
    gwmulmulsub5(&gw,p.z,q.z,p.t,q.t,f,GWMUL_FFT_S1234|next);
    gwmulmuladd5(&gw,p.z,q.z,p.t,q.t,g,next);
    gwmul3(&gw,e,f,p.x,GWMUL_FFT_S12|next);
    gwmul3(&gw,h,g,p.y,GWMUL_FFT_S12|next);
    gwmul3(&gw,f,g,p.z,next);
    gwmul3(&gw,e,h,p.t,next);
}

// Same fused Montgomery xADD as Points::add_fused, with a rotating buffer.
void linear(Point p, Point q, Point diff, Point out) {
    constexpr int next = GWMUL_STARTNEXTFFT;
    gwmulmulsub5(&gw,p.x,q.z,p.z,q.x,out.z,GWMUL_FFT_S1234|next);
    gwmulmulsub5(&gw,p.x,q.x,p.z,q.z,out.x,next);
    gwsquare2(&gw,out.z,out.z,next);
    gwsquare2(&gw,out.x,out.x,next);
    gwmul3(&gw,out.z,diff.x,out.z,GWMUL_FFT_S2|next);
    gwmul3(&gw,out.x,diff.z,out.x,GWMUL_FFT_S2|next);
}
}

int main(int argc, char** argv) {
    if ((argc != 4 && argc != 5) || !freopen(argv[1],"rb",stdin)) return 2;
    const unsigned bits = std::atoi(argv[2]), fft = std::atoi(argv[3]);
    gwinit(&gw);
    gwset_using_polymult(&gw);
    gwset_num_threads(&gw,1);
    gwclear_use_benchmarks(&gw);
    gwset_minimum_fftlen(&gw,fft);
    gwset_will_error_check(&gw);
    if (gwsetup(&gw,1.,2,bits,-1) || gwfftlen(&gw)!=fft) return 3;
    gwerror_checking(&gw,1);
    std::vector<uint32_t> words((bits+31)/32);
    Point r[7], scratch, expected;
    gwnum d = gwalloc(&gw);
    read_value(d,words);
    gwnum a = argc==5 ? gwalloc(&gw) : nullptr;
    if (a) read_value(a,words);
    const int steps = a ? std::atoi(argv[4]) : 12288;
    if (steps <= 0) return 2;
    constexpr int degrees[] = {1,2,3,6};
    puts("bits,fft,rep,degree,steps,seconds,fft_count,maxerr");
    for (int rep=0; rep<=7; ++rep) {
        for (int k=0; k<4; ++k) {
            const int degree = degrees[(rep+k)%4];
            const int header = a ? 2 : 1;
            if (fseek(stdin,static_cast<long>((header+30*((rep+k)%4))*words.size()*4),SEEK_SET)) return 2;
            for (auto& p:r)
                for (auto v:{p.x,p.y,p.z,p.t}) read_value(v,words);
            read_value(expected.x,words);
            read_value(expected.z,words);
            const auto before = gw_get_fft_count(&gw);
            const auto start = std::chrono::steady_clock::now();
            for (int i=0; i<steps; ++i) {
                if (degree==1) {
                    linear(r[0],r[1],r[2],scratch);
                    std::swap(r[0],r[2]);
                    std::swap(r[0],scratch);
                } else {
                    for (int j=0; j<degree; ++j) add(r[j],r[j+1],d,a,scratch);
                }
            }
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            const auto count = gw_get_fft_count(&gw)-before;
            // Compare the final x-coordinate to an independent Montgomery ladder.
            gwunfft(&gw,r[0].z,r[0].z);
            if (degree!=1) {
                gwunfft(&gw,r[0].y,r[0].y);
                gwaddsub4(&gw,r[0].z,r[0].y,r[0].x,r[0].z);
            }
            gwunfft(&gw,r[0].x,r[0].x);
            gwmul3(&gw,r[0].x,expected.z,scratch.x,0);
            gwmul3(&gw,r[0].z,expected.x,scratch.z,0);
            if (gw_test_for_error(&gw) || gw_get_maxerr(&gw)>=0.4 ||
                gwequal(&gw,scratch.x,scratch.z)!=1 || gwiszero(&gw,scratch.z)!=0) {
                fprintf(stderr,"verification failed degree=%d maxerr=%g\n",degree,gw_get_maxerr(&gw));
                return 4;
            }
            printf("%u,%u,%d,%d,%d,%.9f,%llu,%.8g\n",bits,fft,rep,degree,steps,seconds,
                   static_cast<unsigned long long>(count),gw_get_maxerr(&gw));
        }
    }
    gwdone(&gw);
}
