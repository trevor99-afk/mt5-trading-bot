// Just enough of MQL5 to compile mql5/ExecutorEA.mq5 as a Windows console program, so that its real
// code can be run in several processes with injected faults. File calls use the Windows functions MT5
// is assumed to use (share mode 0, MoveFileEx). Orders go to a simulated broker: files in SIM_DIR
// shared by all instances. It never talks to MT5. What it cannot prove: that MT5 behaves the same.
#pragma once
#define _CRT_SECURE_NO_WARNINGS
#define NOMINMAX
#include <windows.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <initializer_list>
#include <string>
#include <vector>
#include <map>

#undef ZeroMemory
typedef unsigned long long ulong;
typedef unsigned int uint;
typedef unsigned short ushort;
typedef long long datetime;

struct string {
   std::string v;
   string() {}
   string(const char *s) : v(s ? s : "") {}
   string(const std::string &s) : v(s) {}
};
inline string operator+(const string &a, const string &b) { return string(a.v + b.v); }
inline string &operator+=(string &a, const string &b) { a.v += b.v; return a; }
inline bool operator==(const string &a, const string &b) { return a.v == b.v; }
inline bool operator!=(const string &a, const string &b) { return a.v != b.v; }

template <class T> struct mql_arr {
   std::vector<T> v;
   T &operator[](size_t i) { if(i >= v.size()) { fprintf(stderr, "array out of range\n"); ExitProcess(99); } return v[i]; }
   const T &operator[](size_t i) const { if(i >= v.size()) { fprintf(stderr, "array out of range\n"); ExitProcess(99); } return v[i]; }
};
template <class T> int ArraySize(const mql_arr<T> &a) { return (int)a.v.size(); }
template <class T> int ArrayResize(mql_arr<T> &a, int n) { a.v.resize(n); return n; }

// ------------------------------------------------------------------ simulator state and fault injection
static std::string g_files, g_sim, g_instance = "0";

static std::string sim_read(const std::string &name, const std::string &dflt) {
   FILE *f = fopen((g_sim + "\\" + name).c_str(), "rb");
   if(!f) return dflt;
   char buf[256]; size_t n = fread(buf, 1, 255, f); fclose(f);
   std::string s(buf, n);
   while(!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
   return s;
}
static bool sim_flag(const std::string &name) { return GetFileAttributesA((g_sim + "\\" + name).c_str()) != INVALID_FILE_ATTRIBUTES; }
// Faults are files "fault.<name>" in SIM_DIR ("fault.<name>.<instance>": one instance only).
// Delays contain milliseconds; the others are on when the file exists.
static bool fault(const std::string &n) { return sim_flag("fault." + n) || sim_flag("fault." + n + "." + g_instance); }
static void fault_delay(const std::string &n) {
   std::string s = sim_read("fault." + n + "." + g_instance, sim_read("fault." + n, ""));
   if(!s.empty()) Sleep((DWORD)atoi(s.c_str()));
}
static void fault_crash(const std::string &n) {
   if(fault("crash_" + n)) TerminateProcess(GetCurrentProcess(), 77);
}
struct BrokerLock {
   HANDLE m;
   BrokerLock() {
      std::string n = "mql5sim_";
      for(char c : g_sim) n += isalnum((unsigned char)c) ? c : '_';
      if(n.size() > 200) n = n.substr(n.size() - 200);
      m = CreateMutexA(0, FALSE, n.c_str());
      WaitForSingleObject(m, INFINITE);
   }
   ~BrokerLock() { ReleaseMutex(m); CloseHandle(m); }
};
static void sim_append(const std::string &name, const std::string &line) {
   FILE *f = 0;
   for(int i = 0; i < 200 && !f; i++) { f = fopen((g_sim + "\\" + name).c_str(), "ab"); if(!f) Sleep(5); }   // Python may be reading it
   if(!f) ExitProcess(98);
   fwrite(line.data(), 1, line.size(), f);
   fwrite("\n", 1, 1, f);
   fclose(f);
}
static void sim_trace(const std::string &s) { BrokerLock l; sim_append("trace.log", g_instance + " " + s); }

// ------------------------------------------------------------------ strings
inline int StringLen(const string &s) { return (int)s.v.size(); }
inline ushort StringGetCharacter(const string &s, int i) { return (unsigned char)s.v[i]; }
inline int StringReplace(string &s, const string &a, const string &b) {
   int n = 0; size_t p = 0;
   while((p = s.v.find(a.v, p)) != std::string::npos) { s.v.replace(p, a.v.size(), b.v); p += b.v.size(); n++; }
   return n;
}
inline int StringTrimLeft(string &s) { size_t p = s.v.find_first_not_of(" \t\r\n"); s.v = p == std::string::npos ? "" : s.v.substr(p); return 0; }
inline int StringTrimRight(string &s) { size_t p = s.v.find_last_not_of(" \t\r\n"); s.v = p == std::string::npos ? "" : s.v.substr(0, p + 1); return 0; }
inline string StringSubstr(const string &s, int a, int n = -1) { return string(s.v.substr(a, n < 0 ? std::string::npos : (size_t)n)); }
inline int StringFind(const string &s, const string &w, int start = 0) { size_t p = s.v.find(w.v, start); return p == std::string::npos ? -1 : (int)p; }
inline int StringSplit(const string &s, ushort sep, mql_arr<string> &out) {
   out.v.clear();
   if(s.v.empty()) return 0;
   size_t a = 0;
   for(;;) {
      size_t p = s.v.find((char)sep, a);
      if(p == std::string::npos) { out.v.push_back(string(s.v.substr(a))); break; }
      out.v.push_back(string(s.v.substr(a, p - a)));
      a = p + 1;
   }
   return (int)out.v.size();
}
inline double StringToDouble(const string &s) { return atof(s.v.c_str()); }
inline long long StringToInteger(const string &s) { return atoll(s.v.c_str()); }
inline string IntegerToString(long long v) { return string(std::to_string(v)); }
inline string IntegerToString(ulong v) { return string(std::to_string(v)); }
inline string IntegerToString(uint v) { return string(std::to_string(v)); }
inline string IntegerToString(int v) { return string(std::to_string(v)); }
inline string DoubleToString(double v, int d = 8) { char b[64]; snprintf(b, 64, "%.*f", d, v); return string(b); }
#define TIME_DATE 1
#define TIME_SECONDS 4
inline string TimeToString(datetime t, int) {
   time_t x = (time_t)t; struct tm g; gmtime_s(&g, &x);
   char b[40]; strftime(b, 40, "%Y.%m.%d %H:%M:%S", &g);
   return string(b);
}

// ------------------------------------------------------------------ misc
inline datetime sim_now() { return (datetime)time(0) + atoll(sim_read("time_offset", "0").c_str()); }
inline datetime TimeGMT() { return sim_now(); }
inline datetime TimeLocal() { return sim_now(); }
inline datetime TimeTradeServer() { return sim_now(); }
inline ulong GetMicrosecondCount() {
   LARGE_INTEGER a, f; QueryPerformanceCounter(&a); QueryPerformanceFrequency(&f);
   return (ulong)(a.QuadPart * 1000000 / f.QuadPart);
}
inline double MathFloor(double v) { return floor(v); }
template <class T> T MathMax(T a, T b) { return a > b ? a : b; }
template <class T> T MathMin(T a, T b) { return a < b ? a : b; }
inline double NormalizeDouble(double v, int d) { double p = pow(10.0, d); return floor(v * p + 0.5) / p; }
template <class T> void ZeroMemory(T &t) { t = T(); }
inline std::string pr(const string &s) { return s.v; }
inline std::string pr(const char *s) { return s; }
inline std::string pr(double v) { return std::to_string(v); }
inline std::string pr(int v) { return std::to_string(v); }
inline std::string pr(uint v) { return std::to_string(v); }
inline std::string pr(ulong v) { return std::to_string(v); }
inline std::string pr(long long v) { return std::to_string(v); }
inline std::string pr(bool v) { return v ? "true" : "false"; }
template <class... A> void Print(const A &...a) {
   std::string s;
   (void)std::initializer_list<int>{(s += pr(a), 0)...};
   sim_trace("PRINT " + s);
}
template <class... A> void Alert(const A &...a) { Print("ALERT ", a...); }
inline void Comment(const string &) {}
inline int GetLastError_mql() { return (int)GetLastError(); }
inline bool EventSetMillisecondTimer(int) { return true; }
inline void EventKillTimer() {}
inline long long ChartID() { return 1000 + atoi(g_instance.c_str()); }
#define INIT_SUCCEEDED 0
#define INIT_FAILED 1
static std::map<std::string, double> g_gv;
inline bool GlobalVariableCheck(const string &n) { return g_gv.count(n.v) > 0; }
inline double GlobalVariableGet(const string &n) { return g_gv[n.v]; }
inline bool GlobalVariableDel(const string &n) { return g_gv.erase(n.v) > 0; }
inline datetime GlobalVariableSet(const string &n, double v) { g_gv[n.v] = v; return sim_now(); }

// ------------------------------------------------------------------ files (real Windows calls)
#undef FILE_SHARE_READ
#undef FILE_SHARE_WRITE
#undef SEEK_SET
#undef SEEK_END
#define FILE_READ 1
#define FILE_WRITE 2
#define FILE_BIN 4
#define FILE_TXT 16
#define FILE_ANSI 32
#define FILE_SHARE_READ 128
#define FILE_SHARE_WRITE 256
#define FILE_REWRITE 512
#define SEEK_SET 0
#define SEEK_END 2
#define INVALID_HANDLE (-1)
static std::map<int, HANDLE> g_h;
static int g_next = 1;
static std::string path_of(const string &n) { return g_files + "\\" + n.v; }
static bool has(const string &n, const char *part) { return n.v.find(part) != std::string::npos; }
static bool in_req(const string &n) { return has(n, "\\req\\"); }
inline int FileOpen(const string &name, int flags) {
   if(has(name, "done.txt") && fault("open_done")) return INVALID_HANDLE;
   if(has(name, "claimed\\") && fault("open_claim")) return INVALID_HANDLE;
   if(has(name, "resp\\") && fault("open_resp")) return INVALID_HANDLE;
   DWORD acc = 0, share = 0, disp = OPEN_EXISTING;
   if(flags & FILE_READ) acc |= GENERIC_READ;
   if(flags & FILE_WRITE) { acc |= GENERIC_WRITE; disp = (flags & FILE_READ) ? OPEN_ALWAYS : CREATE_ALWAYS; }
   if(flags & FILE_SHARE_READ) share |= 1;
   if(flags & FILE_SHARE_WRITE) share |= 2;
   HANDLE h = CreateFileA(path_of(name).c_str(), acc, share, 0, disp, FILE_ATTRIBUTE_NORMAL, 0);
   if(h == INVALID_HANDLE_VALUE) return INVALID_HANDLE;
   g_h[g_next] = h;
   return g_next++;
}
inline void FileClose(int h) { CloseHandle(g_h[h]); g_h.erase(h); }
inline void FileFlush(int h) { FlushFileBuffers(g_h[h]); }
inline bool FileSeek(int h, long long off, int origin) {
   LARGE_INTEGER o; o.QuadPart = off;
   return SetFilePointerEx(g_h[h], o, 0, origin == SEEK_END ? FILE_END : FILE_BEGIN) != 0;
}
inline uint FileWriteString(int h, const string &s) {
   if(fault("short_write")) return 0;
   std::string t;
   for(char c : s.v) { if(c == '\n') t += '\r'; t += c; }
   DWORD n = 0; WriteFile(g_h[h], t.data(), (DWORD)t.size(), &n, 0);
   return n;
}
inline ulong FileSize(int h) { LARGE_INTEGER e; GetFileSizeEx(g_h[h], &e); return (ulong)e.QuadPart; }
inline bool FileIsEnding(int h) {
   LARGE_INTEGER z, p, e; z.QuadPart = 0;
   SetFilePointerEx(g_h[h], z, &p, FILE_CURRENT); GetFileSizeEx(g_h[h], &e);
   return p.QuadPart >= e.QuadPart;
}
inline string FileReadString(int h) {
   std::string s; char c; DWORD n;
   while(ReadFile(g_h[h], &c, 1, &n, 0) && n == 1) { if(c == '\n') break; if(c != '\r') s += c; }
   return string(s);
}
inline bool FileIsExist(const string &n) {
   DWORD a = GetFileAttributesA(path_of(n).c_str());
   return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}
inline bool FileDelete(const string &n) {
   if(in_req(n)) { fault_delay("before_delete_req"); if(fault("delete_req")) return false; }
   if(has(n, "claimed\\") && fault("delete_claim")) return false;
   return DeleteFileA(path_of(n).c_str()) != 0;
}
inline bool FileMove(const string &a, int, const string &b, int flags) {
   if(in_req(a)) {
      fault_delay("before_claim");
      if(fault("claim")) return false;
      if(fault("claim_copies"))                    // a FileMove that copies and leaves the original behind
         return CopyFileA(path_of(a).c_str(), path_of(b).c_str(), !(flags & FILE_REWRITE)) != 0;
   }
   if(has(b, "resp\\") && fault("move_resp")) return false;
   bool ok = MoveFileExA(path_of(a).c_str(), path_of(b).c_str(), (flags & FILE_REWRITE) ? MOVEFILE_REPLACE_EXISTING : 0) != 0;
   if(ok && in_req(a)) fault_crash("after_claim");
   return ok;
}
inline bool FolderCreate(const string &n) { return CreateDirectoryA(path_of(n).c_str(), 0) != 0 || GetLastError() == ERROR_ALREADY_EXISTS; }
static std::map<long long, HANDLE> g_find;
inline long long FileFindFirst(const string &pat, string &name) {
   WIN32_FIND_DATAA d; HANDLE h = FindFirstFileA(path_of(pat).c_str(), &d);
   if(h == INVALID_HANDLE_VALUE) return INVALID_HANDLE;
   name = string(d.cFileName);
   long long id = g_next++;
   g_find[id] = h;
   return id;
}
inline bool FileFindNext(long long h, string &name) {
   WIN32_FIND_DATAA d;
   if(!FindNextFileA(g_find[h], &d)) return false;
   name = string(d.cFileName);
   return true;
}
inline void FileFindClose(long long h) { FindClose(g_find[h]); g_find.erase(h); fault_delay("after_list"); }

// ------------------------------------------------------------------ account, symbol, terminal
enum { ACCOUNT_TRADE_MODE, ACCOUNT_TRADE_ALLOWED, ACCOUNT_TRADE_EXPERT, ACCOUNT_EQUITY, ACCOUNT_LOGIN,
       ACCOUNT_TRADE_MODE_DEMO, ACCOUNT_TRADE_MODE_REAL, TERMINAL_TRADE_ALLOWED, TERMINAL_CONNECTED, MQL_TRADE_ALLOWED,
       SYMBOL_FILLING_FOK = 1, SYMBOL_FILLING_IOC = 2, SYMBOL_FILLING_MODE = 50, SYMBOL_DIGITS, SYMBOL_POINT, SYMBOL_BID,
       SYMBOL_ASK, SYMBOL_VOLUME_MIN, SYMBOL_VOLUME_STEP, SYMBOL_TRADE_STOPS_LEVEL };
enum ENUM_ORDER_TYPE_FILLING { ORDER_FILLING_FOK, ORDER_FILLING_IOC, ORDER_FILLING_RETURN };
inline long long AccountInfoInteger(int what) {
   if(what == ACCOUNT_TRADE_MODE) return sim_flag("real_account") ? ACCOUNT_TRADE_MODE_REAL : ACCOUNT_TRADE_MODE_DEMO;
   return 1;
}
inline double AccountInfoDouble(int) { return atof(sim_read("equity", "10000").c_str()); }
inline bool TerminalInfoInteger(int what) { return what == TERMINAL_CONNECTED ? !sim_flag("disconnected") : !sim_flag("algo_off"); }
inline bool MQLInfoInteger(int) { return true; }
inline bool SymbolSelect(const string &, bool) { return true; }
inline long long SymbolInfoInteger(const string &, int what) { return what == SYMBOL_DIGITS ? 2 : what == SYMBOL_FILLING_MODE ? 1 : 0; }
inline double SymbolInfoDouble(const string &, int what) {
   return what == SYMBOL_POINT ? 0.01 : what == SYMBOL_BID ? 60000.0 : what == SYMBOL_ASK ? 60006.0 : 0.01;
}

// ------------------------------------------------------------------ broker: one line per event in SIM_DIR\broker.log
//   open <ticket> <comment> <magic> <sl> <instance>   |   close <ticket> <instance>
enum { TRADE_ACTION_DEAL = 1, TRADE_ACTION_REMOVE, ORDER_TYPE_BUY = 0, ORDER_TYPE_SELL = 1, POSITION_TYPE_BUY = 0,
       TRADE_RETCODE_REJECT = 10006, TRADE_RETCODE_PLACED = 10008, TRADE_RETCODE_DONE = 10009, TRADE_RETCODE_DONE_PARTIAL = 10010,
       TRADE_RETCODE_TIMEOUT = 10012, TRADE_RETCODE_POSITION_CLOSED = 10036 };
struct MqlTradeRequest {
   int action = 0; ulong position = 0, order = 0; long long magic = 0; string symbol, comment;
   double volume = 0, price = 0, sl = 0, tp = 0; ulong deviation = 0; int type = 0;
   ENUM_ORDER_TYPE_FILLING type_filling = ORDER_FILLING_FOK;
};
struct MqlTradeResult { uint retcode = 0; ulong deal = 0, order = 0; double volume = 0, price = 0; string comment; };
enum { POSITION_MAGIC, POSITION_TYPE, POSITION_SYMBOL, POSITION_VOLUME, POSITION_SL, POSITION_COMMENT, POSITION_TIME,
       ORDER_MAGIC, ORDER_TIME_SETUP, ORDER_COMMENT, DEAL_MAGIC, DEAL_COMMENT, DEAL_POSITION_ID };
struct Pos { ulong ticket; std::string comment; long long magic; double sl; bool open; };
static std::vector<Pos> broker_book() {
   std::vector<Pos> out;
   FILE *f = fopen((g_sim + "\\broker.log").c_str(), "rb");
   if(!f) return out;
   char line[512], c[200];
   while(fgets(line, 512, f)) {
      ulong t; long long m; double sl;
      if(sscanf(line, "open %llu %199s %lld %lf", &t, c, &m, &sl) == 4) out.push_back({t, c, m, sl, true});
      else if(sscanf(line, "close %llu", &t) == 1) for(auto &p : out) if(p.ticket == t) p.open = false;
   }
   fclose(f);
   return out;
}
static std::vector<Pos> live_positions() {
   std::vector<Pos> o;
   if(sim_flag("hide_positions")) return o;        // the terminal has not synchronised yet
   BrokerLock l;
   for(auto &p : broker_book()) if(p.open) o.push_back(p);
   return o;
}
static Pos g_sel;
inline int PositionsTotal() { return (int)live_positions().size(); }
inline ulong PositionGetTicket(int i) {
   auto l = live_positions();
   if(i < 0 || i >= (int)l.size()) return 0;
   g_sel = l[i];
   return g_sel.ticket;
}
inline bool PositionSelectByTicket(ulong t) { for(auto &p : live_positions()) if(p.ticket == t) { g_sel = p; return true; } return false; }
inline long long PositionGetInteger(int what) { return what == POSITION_MAGIC ? g_sel.magic : what == POSITION_TYPE ? POSITION_TYPE_BUY : (long long)sim_now(); }
inline double PositionGetDouble(int what) { return what == POSITION_SL ? g_sel.sl : 0.01; }
inline string PositionGetString(int what) { return what == POSITION_COMMENT ? string(g_sel.comment) : string("BTCUSDm"); }
// pending orders: lines "<ticket> <magic> <comment> <setup_time>" in SIM_DIR\orders.txt (written by the test)
struct Ord { ulong ticket; long long magic, setup; std::string comment; };
static std::vector<Ord> pending_orders() {
   std::vector<Ord> o;
   FILE *f = fopen((g_sim + "\\orders.txt").c_str(), "rb");
   if(!f) return o;
   char line[512], c[200];
   while(fgets(line, 512, f)) {
      Ord x;
      if(sscanf(line, "%llu %lld %199s %lld", &x.ticket, &x.magic, c, &x.setup) == 4) { x.comment = c; o.push_back(x); }
   }
   fclose(f);
   return o;
}
static Ord g_osel;
inline int OrdersTotal() { return (int)pending_orders().size(); }
inline ulong OrderGetTicket(int i) { auto o = pending_orders(); if(i < 0 || i >= (int)o.size()) return 0; g_osel = o[i]; return g_osel.ticket; }
inline bool OrderSelect(ulong t) { for(auto &x : pending_orders()) if(x.ticket == t) { g_osel = x; return true; } return false; }
inline long long OrderGetInteger(int what) { return what == ORDER_MAGIC ? g_osel.magic : g_osel.setup; }
inline string OrderGetString(int) { return string(g_osel.comment); }
// history: every deal ever made (open positions included); the entry deal keeps the order's comment
static std::vector<Pos> g_hist;
inline bool HistorySelect(datetime, datetime) {
   g_hist.clear();
   if(fault("history")) return false;
   if(sim_flag("hide_positions")) return true;
   BrokerLock l;
   g_hist = broker_book();
   return true;
}
inline int HistoryDealsTotal() { return (int)g_hist.size(); }
inline ulong HistoryDealGetTicket(int i) { return i < 0 || i >= (int)g_hist.size() ? 0 : g_hist[i].ticket; }
inline string HistoryDealGetString(ulong t, int) { for(auto &p : g_hist) if(p.ticket == t) return string(p.comment); return string(""); }
inline long long HistoryDealGetInteger(ulong t, int what) { for(auto &p : g_hist) if(p.ticket == t) return what == DEAL_MAGIC ? p.magic : (long long)p.ticket; return 0; }
inline int HistoryOrdersTotal() { return 0; }
inline ulong HistoryOrderGetTicket(int) { return 0; }
inline string HistoryOrderGetString(ulong, int) { return string(""); }
inline long long HistoryOrderGetInteger(ulong, int) { return 0; }

inline bool OrderSend(const MqlTradeRequest &rq, MqlTradeResult &rs) {
   bool opening = rq.action == TRADE_ACTION_DEAL && rq.position == 0;
   if(rq.action == TRADE_ACTION_REMOVE) {
      auto o = pending_orders();
      FILE *f = fopen((g_sim + "\\orders.txt").c_str(), "wb");
      for(auto &x : o) if(x.ticket != rq.order) fprintf(f, "%llu %lld %s %lld\n", x.ticket, x.magic, x.comment.c_str(), x.setup);
      fclose(f);
      rs.retcode = TRADE_RETCODE_DONE;
      return true;
   }
   if(opening && fault("open_placed")) {            // accepted, not filled
      sim_append("orders.txt", "4000 " + std::to_string(rq.magic) + " " + rq.comment.v + " " + std::to_string(sim_now()));
      rs.retcode = TRADE_RETCODE_PLACED; rs.order = 4000;
      return true;
   }
   if(!opening && fault("close_placed")) { rs.retcode = TRADE_RETCODE_PLACED; return true; }
   if(!opening && fault("close_partial")) { rs.retcode = TRADE_RETCODE_DONE_PARTIAL; rs.price = rq.price; return true; }
   if(opening) {
      fault_crash("before_send");
      fault_delay("send");
      if(fault("reject")) { rs.retcode = TRADE_RETCODE_REJECT; rs.comment = string("Rejected"); return false; }
   }
   {
      BrokerLock l;
      auto all = broker_book();
      if(opening) {
         ulong t = 5000 + all.size();
         sim_append("broker.log", "open " + std::to_string(t) + " " + rq.comment.v + " " + std::to_string(rq.magic) + " "
                    + std::to_string(rq.sl) + " " + g_instance);
         rs.order = rs.deal = t; rs.volume = rq.volume; rs.price = rq.price; rs.retcode = TRADE_RETCODE_DONE;
      } else {
         bool found = false;
         for(auto &p : all) if(p.ticket == rq.position && p.open) found = true;
         if(!found) { rs.retcode = TRADE_RETCODE_POSITION_CLOSED; rs.comment = string("Position closed"); return false; }
         sim_append("broker.log", "close " + std::to_string(rq.position) + " " + g_instance);
         rs.retcode = TRADE_RETCODE_DONE; rs.price = rq.price;
      }
   }
   if(opening) {
      fault_crash("after_send");
      if(fault("send_timeout")) { rs.retcode = TRADE_RETCODE_TIMEOUT; rs.comment = string("Request timed out"); return false; }
   }
   return true;
}
#define GetLastError GetLastError_mql
