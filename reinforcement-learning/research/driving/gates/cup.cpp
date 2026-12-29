// Batch successive elimination. Compile from gates with ../lab.cpp at the same
// revision.
#define RL_HELPERS
#include "../lab.cpp"
#undef RL_HELPERS
#include <atomic>
#include <numeric>
#include <sstream>
#include <thread>
using Row = array<float, 3>;
using F = array<float, 4>;
const vector<string> archs = {"table",  "mirror", "tiles",  "graph",
                              "sphere", "radial", "neural", "neural_mirror"};
const vector<string> algs = {"Q",        "ExpectedSARSA", "advantage",
                             "reward",   "sqrtQ",         "sqrtReward",
                             "adaptive", "TDtrace",       "relative",
                             "huber",    "sqrtShort",     "recency"};
const vector<string> tests = {"sanity",    "basic",    "unfamiliar", "practice",
                              "retention", "reversed", "audit"};
// Each row uses a distinct stream. Rows 10–13 are used only in the first audit.
// Rows 14 onward belong to the harder second round.
const Road tracks[] = {
    {.34, .02, .02, 1},    {.48, .025, .045, 1},  {.28, .035, .11, 1},
    {.57, .035, .095, 1},  {.43, .06, .055, 1},   {.36, .045, .15, 1},
    {.53, .045, .10, 1},   {.42, .055, .13, 1},   {.61, .035, .065, 1},
    {.47, .035, .045, -1}, {.63, .035, .082, 1},  {.47, .065, .068, 1},
    {.38, .035, .175, 1},  {.53, .045, .067, -1}, {.66, .043, .105, 1},
    {.52, .069, .107, 1},  {.45, .048, .18, 1},   {.55, .042, .065, -1},
    {.35, .044, .12, -1},  {.61, .041, .116, 1},  {.51, .054, .16, 1},
    {.66, .062, .083, 1},  {.64, .037, .08, -1},  {.45, .04, .14, -1},
    {.7, .04, .08, 1},     {.42, .065, .14, 1},   {.51, .04, .20, 1},
    {.56, .038, .10, -1},  {.41, .03, .13, -1}};
struct Config {
  int id, arch, alg, cf;
  float lr;
};
struct Features {
  int key[8]{}, n = 0;
  float a[8]{};
  void put(int j, float val) {
    key[n] = j;
    a[n++] = val;
  }
  void normalize() {
    float v = 0;
    for (int j = 0; j < n; j++)
      v += a[j] * a[j];
    for (int j = 0; j < n; j++)
      a[j] /= sqrt(v);
  }
};
F enc[S];
Features phi[6][S];
void features() {
  for (int i = 0; i < S; i++)
    enc[i] = {(i / 15 - 3) / 3.f, (i / 3 % 5 - 2) / 2.f, float(i % 3 - 1), 1};
  for (int i = 0; i < S; i++) {
    for (int k = 0; k < 6; k++) {
      auto &f = phi[k][i];
      if (k < 2)
        f.put(i, 1);
      if (k == 2) {
        f.put(i, .9f);
        f.put(S + i / 3, 1);
        f.put(S + 35 + i % 15, 1);
        f.put(S + 50 + (i / 15) * 3 + i % 3, .7f);
      }
      if (k == 3) { // immediate graph neighbours in the state lattice
        f.put(i, 1);
        for (int j : {1, 3, 15}) {
          int d = (i / j) % (j == 1 ? 3 : j == 3 ? 5 : 7);
          if (d > 0)
            f.put(i - j, .27f);
          if (d + 1 < (j == 1 ? 3 : j == 3 ? 5 : 7))
            f.put(i + j, .27f);
        }
      }
      if (k >= 4) {
        vector<pair<float, int>> order;
        for (int j = 0; j < S; j++) {
          float s = 0, aa = 0, bb = 0, dist = 0;
          for (int h = 0; h < 4; h++) {
            float x = enc[i][h], y = enc[j][h];
            s += x * y;
            aa += x * x;
            bb += y * y;
            dist += (x - y) * (x - y);
          }
          order.emplace_back(k == 4 ? 1 - s / sqrt(aa * bb) : dist, j);
        }
        sort(order.begin(), order.end());
        for (int h = 0; h < 8; h++)
          f.put(order[h].second, exp(-(k == 4 ? 24.f : 5.f) * order[h].first));
      }
      f.normalize();
    }
  }
}
float peak(const Row &r) { return max({r[0], r[1], r[2]}); }
int policy(const Row &q, int a) {
  for (int j = 0; j < 3; j++)
    if (q[j] > q[a])
      a = j;
  return a;
}
constexpr int H = 16;
struct Model {
  Config cfg;
  Row tab[S + 71]{}, out[H]{}, hist[S]{};
  int count[S][3]{};
  F in[H]{};
  bool valid = true;
  Model(Config c, int z) : cfg(c) {
    Rng g{uint64_t(z) + 5721};
    for (auto &r : in)
      for (float &v : r)
        v = (g.u() - .5f) * 1.6f;
  }
  // Sparse codes, or a trainable one-hidden-layer tanh network.
  Row predict(int i) {
    Row y{};
    int k = cfg.arch;
    if (k < 6) {
      auto &f = phi[k][i];
      for (int j = 0; j < f.n; j++)
        for (int a = 0; a < 3; a++)
          y[a] += f.a[j] * tab[f.key[j]][a];
    } else {
      for (int j = 0; j < H; j++) {
        float t = tanh(
            inner_product(in[j].begin(), in[j].end(), enc[i].begin(), 0.f));
        for (int a = 0; a < 3; a++)
          y[a] += t * out[j][a];
      }
    }
    for (float v : y)
      if (!isfinite(v) || abs(v) > 150)
        valid = false;
    return y;
  }
  void apply(int i, int a, float step) {
    int k = cfg.arch;
    if (k < 6) {
      auto &f = phi[k][i];
      for (int j = 0; j < f.n; j++) {
        float &v = tab[f.key[j]][a];
        v = clamp(v + step * f.a[j], -12.f, 12.f);
      }
    } else {
      for (int j = 0; j < H; j++) {
        float t = tanh(
            inner_product(in[j].begin(), in[j].end(), enc[i].begin(), 0.f));
        float d = step * .12f * out[j][a] * (1 - t * t);
        for (int b = 0; b < 4; b++)
          in[j][b] = clamp(in[j][b] + d * enc[i][b], -4.f, 4.f);
        out[j][a] = clamp(out[j][a] + step * .12f * t, -4.f, 4.f);
      }
    }
  }
  void change(int i, int a, float r, Row q, Row next) {
    int n = ++count[i][a];
    float &prior = hist[i][a];
    float td = r + .82f * peak(next) - q[a], gap = peak(q) - q[a], e = td;
    switch (cfg.alg) {
    case 1:
      e = r +
          .82f * (.88f * peak(next) + .04f * (next[0] + next[1] + next[2])) -
          q[a];
      break;
    case 2:
      e = td - .3f * gap;
      break;
    case 3:
      e = r - q[a];
      break;
    case 4:
      e = td / sqrt(float(n));
      break;
    case 5:
      e = (r - q[a]) / sqrt(float(n));
      break;
    case 6:
      e = td / (1 + abs(prior - td));
      break;
    case 7:
      e = td + .25f * prior;
      break;
    case 8:
      e = td - .2f * gap / (1 + abs(td));
      break;
    case 9:
      e = clamp(td, -.4f, .4f);
      break;
    case 10:
      e = (r + .35f * peak(next) - q[a]) / sqrt(float(n));
      break;
    case 11:
      e = td / sqrt(float(min(n, 9)));
      break;
    }
    prior = td;
    float step = cfg.lr * clamp(e, -4.f, 4.f);
    apply(i, a, step);
    if (cfg.arch == 1 || cfg.arch == 7)
      apply(S - 1 - i, 2 - a, step);
  }
  void train(int rid, int z, int budget) {
    Rng g{uint64_t(z) * 161789 + 49};
    State s;
    for (int j = 0; j < budget;) {
      int i = s.id();
      Row v = predict(i);
      int a = policy(v, g.pick(3));
      int ex = g.pick(3);
      if (g.u() < .12)
        a = ex;
      Event e = sample(g, tracks[rid < 0 ? (z + j / 128) % 3 : rid]);
      int stride = min(cfg.cf ? 3 : 1, budget - j);
      Outcome y[3];
      Row nx[3];
      for (int m = 0; m < stride; m++) {
        y[m] = move_car(s, (a + m) % 3, e);
        nx[m] = y[m].off ? Row{} : predict(y[m].s.id());
      }
      for (int m = 0; m < stride; m++)
        change(i, (a + m) % 3, y[m].reward, v, nx[m]);
      s = y[0].s;
      j += stride;
    }
  }
  // Save the compiled policy as an action per possible state plus the action
  // values.
  Brain compile() {
    Brain b;
    for (int i = 0; i < S; i++) {
      Row r = predict(i);
      for (int a = 0; a < 3; a++)
        b.q[i][a] = r[a];
    }
    return b;
  }
};
Score score(const Brain &b, int id, int seed, int n) {
  Rng g{uint64_t(seed) * 738337 + 71};
  Score v;
  State s;
  for (int i = 0; i < n; i++) {
    int a = b.policy(s.id(), g.pick(3));
    auto o = move_car(s, a, sample(g, tracks[id]));
    v.good += o.good;
    v.off += o.off;
    s = (i + 1) % 64 ? o.s : State{};
  }
  return {v.good / n, v.off / n, 0};
}
struct Metrics {
  double arrival = 0, warm = 0, fresh = 0, budget = 0, off = 0, forget = 0,
         reverse = 0, elapsed = 0;
  double pre_s = 0, train_s = 0, scratch_s = 0;
  int count = 0, transitions = 0, ok = 0;
  string decision;
  ostringstream audit, model;
};
int learn_bytes(int arch) {
  return arch >= 6 ? H * 7 * 4 : ((arch == 2 ? S + 71 : S) * 3 * 4);
}
void gate(Config c, int g, Metrics &m) {
  auto begin = Timer::now();
  int samples[] = {1, 4, 9, 12, 12, 12, 32};
  int n = samples[g];
  int eval = g == 6 ? 4096 : (g < 2 ? 512 : 1024);
  bool all_finite = true;
  for (int j = 0; j < n; j++) {
    int z = 500000 + g * 100000 + j * 121;
    int track = g <= 1   ? j % 3
                : g == 2 ? 3 + j % 3
                : g == 5 ? 9
                : g == 6 ? 10 + j % 3
                         : 6 + j % 3;
    Model warm(c, z), fresh(c, z);
    int prior = g == 0 ? 48 : g == 1 ? 1024 : 1536;
    auto t = Timer::now();
    warm.train(-1, z, prior);
    m.pre_s += sec(t);
    m.transitions += prior;
    Brain pre = warm.compile();
    Score arr = score(pre, track, z + 30, eval);
    m.arrival += arr.good;
    double adapt = arr.good, scratch = 0, equal = 0, off = arr.off, loss = 0,
           rev = 0;
    if (g >= 3) {
      int steps = g == 5 ? 1536 : 512;
      t = Timer::now();
      warm.train(track, z + 1, steps);
      m.train_s += sec(t);
      t = Timer::now();
      fresh.train(track, z + 1, steps);
      m.scratch_s += sec(t);
      m.transitions += 2 * steps;
      auto pie = warm.compile();
      auto e1 = score(pie, track, z + 30, eval);
      adapt = e1.good;
      off = e1.off;
      scratch = score(fresh.compile(), track, z + 30, eval).good;
      fresh.train(track, z + 2, prior);
      m.transitions += prior;
      equal = score(fresh.compile(), track, z + 30, eval).good;
      loss = score(pre, j % 3, z + 41, eval).good -
             score(pie, j % 3, z + 41, eval).good;
      if (g == 5)
        rev = adapt;
      if (g == 6) {
        Model restart(c, z);
        restart.train(-1, z, prior);
        restart.train(13, z + 1, 1536);
        m.transitions += prior + 1536;
        rev = score(restart.compile(), 13, z + 30, eval).good;
        all_finite &= restart.valid;
        m.audit << c.id << "," << z << "," << track << "," << arr.good << ","
                << adapt << "," << scratch << "," << equal << "," << off << ","
                << loss << "," << rev << "\n";
        // Full action values on all states for the independently trained audit
        // pilots.
        for (int stage = 0; stage < 2; stage++) {
          auto &b = stage ? pie : pre;
          m.model << c.id << " " << z << " " << stage;
          for (auto &qq : b.q)
            for (float v : qq)
              m.model << " " << setprecision(9) << v;
          m.model << "\n";
        }
      }
    }
    m.warm += adapt;
    m.fresh += scratch;
    m.budget += equal;
    m.off += off;
    m.forget += loss;
    m.reverse += rev;
    all_finite &= warm.valid && fresh.valid;
  }
  m.count = n;
  m.arrival /= n;
  m.warm /= n;
  m.fresh /= n;
  m.budget /= n;
  m.off /= n;
  m.forget /= n;
  m.reverse /= n;
  m.elapsed = sec(begin);
  m.decision = "advance";
  if (!all_finite)
    m.decision = "unstable";
  else if (g == 0 && learn_bytes(c.arch) > 4096)
    m.decision = "storage";
  else if (g == 1 && m.arrival < .79)
    m.decision = "source";
  else if (g == 2 && m.arrival < .83)
    m.decision = "cold_start";
  else if (g == 2 && m.off > .045)
    m.decision = "departures";
  else if (g == 3 && m.warm < m.fresh + .015)
    m.decision = "small_transfer";
  else if (g == 3 && m.warm < m.budget - .025)
    m.decision = "lesson_cost";
  else if (g == 4 && m.forget > .025)
    m.decision = "forgetting";
  else if (g == 4 && m.warm < .84)
    m.decision = "practice";
  else if (g == 5 && m.reverse < .74)
    m.decision = "failed_reversal";
  else if (g == 5 && m.reverse < m.fresh - .07)
    m.decision = "negative_transfer";
  else if (g == 6) {
    m.decision = m.arrival >= .82 && m.warm >= .84 && m.warm >= m.fresh + .01 &&
                         m.warm >= m.budget - .025 && m.off <= .04 &&
                         m.forget <= .025 && m.reverse >= .74
                     ? "pass"
                     : "audit_fail";
  }
  m.ok = m.decision == "advance" || m.decision == "pass";
}
#ifndef CUP_HELPERS
int main(int argc, char **argv) {
  int workers = argc > 1 ? clamp(atoi(argv[1]), 1, 8) : 4;
  vector<Config> active;
  features();
  int id = 0;
  for (int arch = 0; arch < (int)archs.size(); arch++)
    for (int alg = 0; alg < (int)algs.size(); alg++)
      for (int cf = 0; cf <= 1; cf++)
        for (float lr : {.14f, .4f, .85f})
          active.push_back({id++, arch, alg, cf, lr});
  ofstream log("gates.csv"), detail("audit.csv"), models("values.txt");
  log << "id,architecture,rule,branch,alpha,gate,seeds,arrival,warm,scratch,"
         "equal,off,forget,reverse,pass,decision,weight_bytes,transitions,pre_"
         "s,new_s,scratch_s,job_s\n";
  detail << "id,seed,track,arrival,warm,scratch,equal,off,forget,reverse\n";
  auto start = Timer::now();
  for (int g = 0; g < (int)tests.size() && !active.empty(); g++) {
    int count = int(active.size());
    vector<Metrics> score(count);
    atomic<int> counter{0};
    vector<thread> jobs;
    auto run = [&]() {
      while (true) {
        int j = counter.fetch_add(1);
        if (j >= count)
          return;
        gate(active[j], g, score[j]);
      }
    };
    for (int j = 0; j < workers; j++)
      jobs.emplace_back(run);
    for (auto &t : jobs)
      t.join();
    vector<Config> passed;
    for (int j = 0; j < count; j++) {
      auto &c = active[j];
      auto &m = score[j];
      if (m.ok)
        passed.push_back(c);
      log << setprecision(10) << c.id << "," << archs[c.arch] << ","
          << algs[c.alg] << "," << c.cf << "," << c.lr << "," << tests[g] << ","
          << m.count << "," << m.arrival << "," << m.warm << "," << m.fresh
          << "," << m.budget << "," << m.off << "," << m.forget << ","
          << m.reverse << "," << m.ok << "," << m.decision << ","
          << learn_bytes(c.arch) << "," << m.transitions << "," << m.pre_s
          << "," << m.train_s << "," << m.scratch_s << "," << m.elapsed << "\n";
      if (g == 6) {
        detail << m.audit.str();
        models << m.model.str();
      }
    }
    log.flush();
    cout << tests[g] << " " << count << " entered, " << passed.size()
         << " passed, elapsed " << sec(start) << " s" << endl;
    active = passed;
  }
  cout << "Finalists " << active.size() << ". Total " << sec(start)
       << " seconds, " << workers << " workers" << endl;
}
#endif
