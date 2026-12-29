#define CUP_HELPERS
#include "cup.cpp"
#include <set>
// Only those who passed the first audit may continue. No re-entry.
const string phase[] = {"short", "switch", "rank", "sealed"};
struct Record {
  double a = 0, w = 0, s = 0, e = 0, o = 0, r = 0, t = 0, p = 0, b = 0,
         cost = 0;
  int count = 0;
  string why;
  ostringstream rows, values;
  double merit() const { return .25 * a + .35 * w + .40 * r - 1.5 * o; }
};
void race(Config c, int stage, Record &rec) {
  int n = stage == 3 ? 192 : stage == 2 ? 72 : 36;
  auto begin = Timer::now();
  bool valid = true;
  for (int j = 0; j < n; j++) {
    int z = 2000000 + 100000 * stage + j * 113;
    int main = stage < 2 ? 14 : stage == 2 ? 19 : 24;
    int id = main + j % 3, rev = main + 3 + j % 2;
    Model home(c, z), scratch(c, z);
    auto t = Timer::now();
    home.train(-1, z, 768);
    rec.p += sec(t);
    auto base = home.compile();
    int nsteps = stage == 3 ? 4096 : 1536;
    auto arrival = score(base, id, z + 22, nsteps);
    auto trained = home;
    t = Timer::now();
    trained.train(id, z + 1, 128);
    rec.t += sec(t);
    t = Timer::now();
    scratch.train(id, z + 1, 128);
    rec.b += sec(t);
    auto fit = trained.compile();
    auto adapt = score(fit, id, z + 22, nsteps);
    auto fresh = score(scratch.compile(), id, z + 22, nsteps);
    scratch.train(id, z + 2, 768);
    auto equal = score(scratch.compile(), id, z + 22, nsteps);
    valid &= scratch.valid && trained.valid && home.valid;
    double reverse = 0;
    if (stage > 0) {
      home.train(rev, z + 3, 384);
      reverse = score(home.compile(), rev, z + 34, nsteps).good;
      valid &= home.valid;
    }
    rec.a += arrival.good;
    rec.w += adapt.good;
    rec.s += fresh.good;
    rec.e += equal.good;
    rec.o += adapt.off;
    rec.r += reverse;
    if (stage == 3) {
      rec.rows << setprecision(10) << c.id << "," << z << "," << id << ","
               << rev << "," << arrival.good << "," << adapt.good << ","
               << fresh.good << "," << equal.good << "," << adapt.off << ","
               << reverse << "\n";
      for (int k = 0; k < 2; k++)
        save(rec.values, k ? fit : base, to_string(c.id), z, id, k * 128);
    }
  }
  rec.count = n;
  rec.a /= n;
  rec.w /= n;
  rec.s /= n;
  rec.e /= n;
  rec.o /= n;
  rec.r /= n;
  rec.why = "advance";
  if (!valid)
    rec.why = "unstable";
  else if (stage == 0 && rec.w < .815)
    rec.why = "short_accuracy";
  else if (stage == 0 && rec.w < rec.s + .065)
    rec.why = "small_advantage";
  else if (stage == 0 && rec.w < rec.e - .015)
    rec.why = "full_cost";
  else if (stage == 1 && rec.r < .70)
    rec.why = "slow_switch";
  else if (stage == 3)
    rec.why = rec.w >= .81 && rec.w >= rec.s + .06 && rec.w >= rec.e - .015 &&
                      rec.r >= .70 && rec.o <= .045
                  ? "confirmed"
                  : "failed";
  rec.cost = sec(begin);
}
int main(int argc, char **argv) {
  features();
  ifstream f("gates.csv");
  if (!f)
    return 1;
  string line;
  set<int> eligible;
  while (getline(f, line)) {
    if (line.find(",audit,") != string::npos &&
        line.find(",pass,") != string::npos)
      eligible.insert(stoi(line));
  }
  vector<Config> active;
  int id = 0;
  for (int a = 0; a < int(archs.size()); ++a)
    for (int r = 0; r < int(algs.size()); ++r)
      for (int cf = 0; cf < 2; cf++)
        for (float rate : {.14f, .4f, .85f}) {
          if (eligible.count(id))
            active.push_back({id, a, r, cf, rate});
          id++;
        }
  int workers = argc > 1 ? clamp(atoi(argv[1]), 1, 8) : 4;
  ofstream log("final.csv"), detail("sealed.csv"), models("sealed-actors.txt");
  log << "id,gate,n,arrival,warm,scratch,equal,off,reverse,merit,pre_s,new_s,"
         "scratch_s,job_s,decision\n";
  detail
      << "id,seed,road,reverse_road,arrival,warm,scratch,equal,off,reverse\n";
  auto t0 = Timer::now();
  for (int g = 0; g < 4 && !active.empty(); ++g) {
    int n = active.size();
    vector<Record> rec(n);
    atomic<int> index{0};
    vector<thread> jobs;
    for (int w = 0; w < workers; w++)
      jobs.emplace_back([&] {
        while (true) {
          int k = index.fetch_add(1);
          if (k >= n)
            return;
          race(active[k], g, rec[k]);
        }
      });
    for (auto &j : jobs)
      j.join();
    vector<int> order(n);
    iota(order.begin(), order.end(), 0);
    if (g == 2)
      stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return rec[a].merit() > rec[b].merit();
      });
    vector<Config> next;
    for (int k : order) {
      auto &c = active[k];
      auto &r = rec[k];
      if (g == 2 && next.size() >= 5)
        r.why = "rank_cut";
      if (r.why == "advance" || r.why == "confirmed")
        next.push_back(c);
      log << setprecision(10) << c.id << "," << phase[g] << "," << r.count
          << "," << r.a << "," << r.w << "," << r.s << "," << r.e << "," << r.o
          << "," << r.r << "," << r.merit() << "," << r.p << "," << r.t << ","
          << r.b << "," << r.cost << "," << r.why << "\n";
      if (g == 3) {
        detail << r.rows.str();
        models << r.values.str();
      }
    }
    cout << phase[g] << " " << n << " entered, " << next.size()
         << " passed, elapsed " << sec(t0) << " s" << endl;
    active = next;
  }
  return 0;
}
