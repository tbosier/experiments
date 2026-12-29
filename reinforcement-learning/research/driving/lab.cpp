// A reproducible search over arithmetic learning rules. Build with C++17.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>
using namespace std;
using Timer = chrono::steady_clock;
double sec(Timer::time_point t) {
  return chrono::duration<double>(Timer::now() - t).count();
}
struct Rng {
  uint64_t x;
  uint32_t word() {
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    return (x * UINT64_C(2685821657736338717)) >> 32;
  }
  int pick(int n) { return word() % n; }
  float u() { return (word() >> 8) * (1.f / 16777216); }
};
struct Road {
  float curve, gust, slip;
  int power;
};
const Road roads[] = {
    {.34, .01, .04, 1},
    {.42, .04, .02, 1},
    {.25, .02, .09, 1}, // source, 0-2
    {.50, .06, .06, 1},
    {.41, .07, .12, 1},
    {.35, .035, .13, 1}, // development
    {.60, .045, .06, 1},
    {.465, .085, .09, 1},
    {.31, .05, .19, 1}, // unseen
    {.44, .04, .025, -1},
    {.44, .04, .025, 2} // reversed wiring and stronger steering
};
struct Event {
  int turn, wind, traction;
};
Event sample(Rng &g, const Road &r) {
  int a = g.pick(2) * 2 - 1, b = g.pick(2) * 2 - 1;
  return {g.u() < r.curve ? a : 0, g.u() < r.gust ? b : 0,
          g.u() < r.slip ? 0 : r.power};
}
struct State {
  int x = 0, v = 0, d = 0;
  int id() const { return ((x + 3) * 5 + v + 2) * 3 + d + 1; }
};
struct Outcome {
  State s;
  float reward;
  int good, off;
};
Outcome move_car(State s, int a, Event e) {
  int v = clamp(s.v + (a - 1) * e.traction - s.d + e.wind, -2, 2);
  int x = s.x + v;
  bool off = abs(x) > 3;
#ifdef DELAYED
  float r =
      -(.24f * abs(s.x) + .055f * abs(s.v) + .016f * abs(a - 1) + .9f * off);
#else
  float r = -(.24f * abs(x) + .055f * abs(v) + .016f * abs(a - 1) + .9f * off);
#endif
  return {{off ? 0 : x, off ? 0 : v, e.turn}, r, int(abs(x) <= 1), int(off)};
}
constexpr int S = 7 * 5 * 3;
struct Brain {
  float q[S][3]{}, last[S][3]{};
  unsigned int count[S][3]{};
  int policy(int i, int tie) const {
    int a = tie;
    for (int j = 0; j < 3; j++)
      if (q[i][j] > q[i][a])
        a = j;
    return a;
  }
  float best(int i) const { return max({q[i][0], q[i][1], q[i][2]}); }
};
// Two arithmetic operations can form a correction or a replacement for TD.
// All operands are available to an online learner. The search sees no test
// roads.
const string names[] = {"td",     "r",          "q",   "next", "gap", "prev",
                        "abs_td", "inv_sqrt_n", "one", "zero", "z"};
const string ops[] = {"+", "-", "*", "min", "max", "avg"};
float combine(int op, float a, float b) {
  switch (op) {
  case 0:
    return a + b;
  case 1:
    return a - b;
  case 2:
    return a * b;
  case 3:
    return min(a, b);
  case 4:
    return max(a, b);
  default:
    return .5f * (a + b);
  }
}
const float eta[] = {.03f, .07f, .15f, .25f, .4f, .6f, .85f};
const float disc[] = {0, .35f, .55f, .7f, .82f, .92f, .98f};
struct Rule {
  // learning rate, discount, (op1,arg1,arg2), (op2,arg1,arg2)
  array<int, 8> c{3, 5, 0, 0, 9, 0, 10, 9};
  string expr() const {
    string z = ops[c[2]] + "(" + names[c[3]] + " " + names[c[4]] + ")";
    auto term = [&](int i) { return i == 10 ? z : names[i]; };
    return ops[c[5]] + "(" + term(c[6]) + " " + term(c[7]) + ")";
  }
  void mutate(Rng &g) {
    int n[] = {7, 7, 6, 10, 10, 6, 11, 11};
    int j = g.pick(8);
    c[j] = (c[j] + 1 + g.pick(n[j] - 1)) % n[j];
  }
  void update(Brain &w, int i, int a, Outcome o, float peak, float nxt) const {
    float &q = w.q[i][a], &prev = w.last[i][a];
    float td = o.reward + (1 - o.off) * disc[c[1]] * nxt - q;
    float t[11] = {
        td,       o.reward, q,       (1 - o.off) * nxt,
        peak - q, prev,     abs(td), 1.f / sqrt(float(++w.count[i][a])),
        1,        0,        0};
    t[10] = combine(c[2], t[c[3]], t[c[4]]);
    float change = combine(c[5], t[c[6]], t[c[7]]);
    q = clamp(q + eta[c[0]] * clamp(change, -4.f, 4.f), -12.f, 12.f);
    prev = td;
  }
};
constexpr int lesson = 2048;
long long steps = 0;
// With branching the other two actions get the same wind, slip and next turn.
// All targets use the values from before the step, even on a self-transition.
void learn(Brain &w, const Rule &rule, int id, int seed, int budget,
           bool branched) {
  Rng g{uint64_t(seed) * 193133 + 431};
  State s;
  int stride = branched ? 3 : 1;
  for (int k = 0; k < budget; k += stride) {
    int i = s.id();
    int a = w.policy(i, g.pick(3));
    float u = g.u();
    int alt = g.pick(3);
    if (u < .12f)
      a = alt;
    int rid = id < 0 ? (k / 128 + seed) % 3 : id;
    Event e = sample(g, roads[rid]);
    int m = min(stride, budget - k);
    Outcome out[3];
    float nxt[3];
    for (int j = 0; j < m; j++) {
      out[j] = move_car(s, (a + j) % 3, e);
      nxt[j] = w.best(out[j].s.id());
    }
    float peak = w.best(i);
    for (int j = 0; j < m; j++)
      rule.update(w, i, (a + j) % 3, out[j], peak, nxt[j]);
    s = out[0].s;
  }
  steps += budget;
}
struct Score {
  double good = 0, off = 0, reward = 0;
};
Score evaluate(const Brain &w, int id, int seed, int n, bool manual = false) {
  Rng g{uint64_t(seed) * 719333 + 77839};
  State s;
  Score z;
  for (int k = 0; k < n; k++) {
    int tie = g.pick(3);
    int a = manual ? 1 + clamp(s.d - s.v - s.x, -1, 1) : w.policy(s.id(), tie);
    Outcome o = move_car(s, a, sample(g, roads[id]));
    z.good += o.good;
    z.off += o.off;
    z.reward += o.reward;
    s = o.s;
    if ((k + 1) % 64 == 0)
      s = State{};
  }
  return {z.good / n, z.off / n, z.reward / n};
}
double fitness(const Rule &r, int seed, int pairs) {
  double f = 0;
  for (int i = 0; i < pairs; i++) {
    int t = seed + i * 97, road = 3 + i % 3;
    Brain w;
    learn(w, r, -1, t, lesson, false);
    for (int j = 0; j < 3; j++) {
      auto z = evaluate(w, road, t + 621 + j, 512);
      f += z.good - 2 * z.off + .15 * z.reward;
      if (j < 2)
        learn(w, r, road, t + 375 + j, 256, false);
    }
  }
  return f / (pairs * 3);
}
struct Candidate {
  Rule r;
  double score;
};
bool better(const Candidate &a, const Candidate &b) {
  return a.score > b.score;
}
void record(ostream &o, string label, const Rule &r, double sc) {
  o << label << "," << sc << "," << eta[r.c[0]] << "," << disc[r.c[1]] << ","
    << r.expr();
  for (auto x : r.c)
    o << "," << x;
  o << "\n";
}
void search() {
  ofstream log("search.csv"), pick("chosen.txt"), summary("search_cost.csv");
  log << "stage,score,alpha,gamma,expression,a,g,o1,x,y,o2,u,v\n";
  summary << "arm,unique,train_transitions,seconds\n";

  Rng rng{7621357};
  auto start = Timer::now();
  for (int which = 0; which < 3; which++) {
    int count = 0;
    steps = 0;
    auto began = Timer::now();
    vector<Candidate> pool;
    map<array<int, 8>, bool> tried;
    bool evolve = which == 1;
    int end = evolve ? 48 : 1;
    for (int gen = 0; gen < end; gen++) {
      auto old = pool;
      int k = 0;
      while (k < (evolve ? 96 : 49)) {
        Rule r;
        if (!evolve) {
          r.c[0] = k % 7;
          r.c[1] = k / 7;
          if (which == 2) {
            r.c[5] = 2;
            r.c[6] = 0;
            r.c[7] = 7;
          }
        } else if (old.empty() || rng.u() < .22) {
          int times = 1 + rng.pick(14);
          while (times--)
            r.mutate(rng);
        } else {
          r = old[rng.pick(int(old.size()))].r;
          int times = 1 + rng.pick(4);
          while (times--)
            r.mutate(rng);
        }
        if (!tried.emplace(r.c, true).second)
          continue;
        ++k;
        ++count;
        double sc = fitness(r, 722, 36);
        pool.push_back({r, sc});
        record(log, evolve ? to_string(gen) : (which == 2 ? "decay" : "grid"),
               r, sc);
      }
      stable_sort(pool.begin(), pool.end(), better);
      if (evolve)
        pool.resize(32);
      if (!evolve || gen % 6 == 5) {
        cout << which << " generation " << gen << " " << pool[0].score << " "
             << pool[0].r.expr() << " " << sec(start) << " s" << endl;
        log.flush();
      }
    }
    for (auto &p : pool) {
      p.score = fitness(p.r, 16032, 120);
      record(log,
             evolve ? "selection"
                    : (which == 2 ? "decay_selection" : "grid_selection"),
             p.r, p.score);
    }
    stable_sort(pool.begin(), pool.end(), better);
    summary << (evolve ? "search" : (which == 2 ? "decay" : "grid")) << ","
            << count << "," << steps << "," << setprecision(10) << sec(began)
            << "\n";
    record(cout, evolve ? "discovered" : (which == 2 ? "decay" : "tuned"),
           pool[0].r, pool[0].score);
    for (int j = 0; j < 8; j++)
      pick << (j ? " " : "") << pool[0].r.c[j];
    pick << "\n";
  }
}
void save(ostream &f, const Brain &w, const string &label, int seed, int road,
          int step) {
  f << label << " " << seed << " " << road << " " << step;
  for (auto &qs : w.q)
    for (float q : qs)
      f << " " << q;
  f << "\n";
}
void bench(bool dev) {
  vector<Rule> rules(4);
  ifstream input("chosen.txt");
  for (int i = 1; i < 4; i++)
    for (int &x : rules[i].c)
      if (!(input >> x))
        throw runtime_error("No selection file");
  vector<string> name = {"Q", "tuned", "found", "decay"};
  ofstream raw(dev ? "dev.csv" : "roads.csv"),
      snap(dev ? "dev-actors.txt" : "actors.txt");
  snap << setprecision(9);
  raw << "seed,road,method,prior,branch,prior_n,target_n,prior_s,target_s,"
         "checks_s,val_good,good,off,reward\n";
  raw << setprecision(10);
  auto start = Timer::now();
  int rep = dev ? 6 : 48;
  for (int ii = 0; ii < rep; ii++) {
    int z = (dev ? 38000 : 88000) + ii * 107;
    for (int id = (dev ? 3 : 6); id < (dev ? 6 : 11); id++) {
      for (int l = 0; l < 17; l++) {
        int m = (l + ii + id) % 17;
        int prior = m % 2, branch = (m / 2) % 2;
        bool manual = m == 16;
        Rule r = rules[manual ? 0 : m / 4];
        string label = manual ? "feedback" : name[m / 4];
        Brain w;
        auto t = Timer::now();
        if (prior)
          learn(w, r, -1, z, lesson, branch);
        double cost0 = prior ? sec(t) : 0, cost = 0, checks = 0;
        bool selected = false;
        for (int k = 0; k <= (manual ? 0 : 16); k++) {
          if (k) {
            t = Timer::now();
            learn(w, r, id, z + 11 + k, 256, branch);
            cost += sec(t);
          }
          t = Timer::now();
          auto v = evaluate(w, id, z + 51, 2048, manual);
          checks += sec(t);
          auto test = evaluate(w, id, z + 52, 4096, manual);
          raw << z << "," << id << "," << label << "," << prior << "," << branch
              << "," << (prior ? lesson : 0) << "," << 256 * k << "," << cost0
              << "," << cost << "," << checks << "," << v.good << ","
              << test.good << "," << test.off << "," << test.reward << "\n";
          if (!manual && !selected && (v.good >= .90 || k == 16)) {
            if (!dev)
              save(snap, w, label + to_string(prior) + to_string(branch), z, id,
                   k * 256);
            selected = true;
          }
        }
      }
    }
  }
  cout << "Total benchmark time including evaluation and output " << sec(start)
       << " s" << endl;
}
#ifndef RL_HELPERS
int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  string mode = argv[1];
  if (mode == "search")
    search();
  else if (mode == "dev" || mode == "test")
    bench(mode == "dev");
  else
    return 2;
  return 0;
}
#endif
