"""Compare CPU sampling probabilities to the unmodified Windows v1.1.0 code, bit for bit."""
from pathlib import Path
import subprocess
import tempfile

src = Path(__file__).resolve().parents[1]
unit = 'src/spec/speculative.cpp'
old = subprocess.check_output(['git', '-C', src, 'show', '2501a474d46c39374333e264ed02331b18edc460:'+unit], text=True)
new = (src / unit).read_text()

def extract(source):
    start = source.index('void softmax_temp(')
    return source[start:source.index('bool has_logit_modifiers(', start)]

program = '''
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
namespace original {
''' + extract(old) + '\n}\nnamespace tuned {\n' + extract(new) + r'''
}
int main() {
    std::mt19937 gen(2026);
    std::vector<float> a, b;
    int checks = 0;
    for (int n : {1, 17, 63, 64, 65, 128, 257, 4096, 201824}) {
        std::vector<float> in(n);
        for (int kind = 0; kind < 5; ++kind) {
            for (auto& x : in) {
                x = kind == 0 ? 0.f : float(int(gen()%1000)-500) / (kind==1 ? 8.f : 130.f);
                if (kind==2) x = std::round(x);
                if (kind==3 && gen()%5) x = -1e38f;
                if (kind==4) x = -1e38f;
            }
            for (float p : {0.01f, 0.5f, 0.9f, 0.99f, 0.99999f, 1.f})
            for (int k : {0, 40, 80})
            for (float minp : {0.f, 0.01f}) {
                original::softmax_sample_probs(in.data(), n, .7f, p, k, minp, a);
                tuned::softmax_sample_probs(in.data(), n, .7f, p, k, minp, b);
                if (a.size()!=b.size() || std::memcmp(a.data(), b.data(), n*sizeof(float))) {
                    std::fprintf(stderr, "Mismatch: V=%d kind=%d p=%f k=%d minp=%f\n",n,kind,p,k,minp);
                    return 1;
                }
                ++checks;
            }
        }
    }
    std::printf("PASS: %d probability vectors identical (bitwise)\n",checks);
}
'''
with tempfile.TemporaryDirectory() as folder:
    exe = Path(folder) / 'check'
    subprocess.run(['g++', '-std=c++20', '-O3', '-march=native', '-ffp-contract=off', '-x', 'c++', '-', '-o', exe], input=program, text=True, check=True)
    subprocess.run([exe], check=True)
