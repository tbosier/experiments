#define CUP_HELPERS
#include "cup.cpp"
// Same controller and update. Change only which transitions we see.
void fit(Model &agent, int z, int budget) {
  Rng g{uint64_t(z) * 161789 + 49}, extra{uint64_t(z) * 368431 + 921};
  State s;
  for (int j = 0; j < budget;) {
    int i = s.id();
    Row q = agent.predict(i);
    int a = policy(q, g.pick(3));
    int alt = g.pick(3);
    if (g.u() < .12)
      a = alt;
    Road source = tracks[(z + j / 128) % 3];
    Event e = sample(g, source);
    Outcome y[3];
    Row nx[3];
    int stride = min(agent.cfg.cf ? 3 : 1, budget - j);
    for (int m = 0; m < stride; m++) {
      Event change = m > 0 && agent.cfg.cf == 2 ? sample(extra, source) : e;
      y[m] = move_car(s, (a + m) % 3, change);
      nx[m] = y[m].off ? Row{} : agent.predict(y[m].s.id());
    }
    for (int m = 0; m < stride; m++)
      agent.change(i, (a + m) % 3, y[m].reward, q, nx[m]);
    s = y[0].s;
    j += stride;
  }
}
Score check(Brain &b, int z, Road r, bool feedback) {
  Rng g{uint64_t(z) * 80897 + 4273};
  State s;
  Score v;
  for (int j = 0; j < 4096; j++) {
    int a = b.policy(s.id(), g.pick(3));
    if (feedback)
      a = 1 + clamp(s.d - s.v - s.x, -1, 1);
    auto y = move_car(s, a, sample(g, r));
    v.good += y.good;
    v.off += y.off;
    s = (j + 1) % 64 ? y.s : State{};
  }
  return {v.good / 4096, v.off / 4096, 0};
}
int main() {
  features();
  ifstream final("final.csv");
  if (!final)
    return 1;
  vector<int> ids;
  string line;
  while (getline(final, line)) {
    if (line.find(",sealed,") != string::npos &&
        line.find(",confirmed") != string::npos)
      ids.push_back(stoi(line));
  }
  ofstream out("ablation.csv");
  out << "id,seed,mode,arrival,off,reverse,train_s\n" << setprecision(10);
  auto start = Timer::now();
  for (int j = 0; j < 256; j++) {
    int seed = 3600000 + 163 * j;
    Rng g{uint64_t(seed) * 4399 + 99};
    Road r{.35f + .34f * g.u(), .025f + .045f * g.u(), .06f + .095f * g.u(), 1};
    for (int id : ids) {
      int rate = id % 3;
      Config c{id, id / 72, (id % 72) / 6, 1,
               rate == 2   ? .85f
               : rate == 1 ? .4f
                           : .14f};
      for (int k = 0; k < 4; k++) {
        c.cf = (j + k) % 4;
        Model agent(c, seed);
        auto t = Timer::now();
        if (c.cf < 3)
          fit(agent, seed, 768);
        double cost = sec(t);
        Brain b = agent.compile();
        if (c.cf == 1) {
          Model paired(c, seed);
          paired.train(-1, seed, 768);
          auto x = paired.compile();
          for (int h = 0; h < S; h++)
            for (int a = 0; a < 3; a++)
              if (b.q[h][a] != x.q[h][a])
                return 2;
        }
        auto normal = check(b, seed + 1, r, c.cf == 3);
        auto flip = r;
        flip.power = -1;
        auto reversed = check(b, seed + 1, flip, c.cf == 3);
        out << id << "," << seed << "," << c.cf << "," << normal.good << ","
            << normal.off << "," << reversed.good << ","
            << (c.cf == 3 ? 0 : cost) << "\n";
      }
    }
  }
  cout << "Ablations: " << sec(start) << " seconds" << endl;
  return 0;
}
