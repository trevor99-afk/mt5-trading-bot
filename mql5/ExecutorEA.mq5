//+------------------------------------------------------------------+
//| ExecutorEA.mq5                                                    |
//| Executes the Linux trading bot's orders on a DEMO account only.   |
//|                                                                  |
//| Requests: MQL5\Files\exec\req\<id>.req, one line:                 |
//|   open ID SYMBOL buy|sell VOLUME SL TP EXPIRY_UTC DEADLINE_UTC    |
//|   close ID TICKET                                                 |
//|   closeall ID                                                     |
//|   settle ID      (burns ID so it can never open; tells what MT5   |
//|                   knows about it: position, order, deals)         |
//| Answers:  MQL5\Files\exec\resp\<id>.json                          |
//| Heartbeat: MQL5\Files\exec\heartbeat.json (every second)          |
//|                                                                  |
//| Safety (enforced here, whatever the bot sends):                   |
//| - refuses to start on a non-DEMO account and re-checks per order  |
//| - every open needs a stop-loss on the correct side of the market  |
//| - symbol whitelist, max lots per order, max open positions        |
//| - signal IDs are single-use; expired signals are rejected         |
//| - each position carries its deadline; the EA closes it at the     |
//|   deadline even if the bot has stopped                            |
//| - a bot position found WITHOUT a stop-loss is closed at once      |
//| - equity backstop: if equity falls InpBackstopPct below its peak, |
//|   everything is closed and new opens are refused until reset      |
//| Only positions with this EA's magic number are ever touched.      |
//|                                                                  |
//| One request is executed at most once (fix 2026-11-29):            |
//| - only the instance holding exec\executor.lock executes requests; |
//|   any other instance waits, and only closes unprotected/overdue   |
//|   positions                                                       |
//| - a request is renamed into exec\claimed\ before it is read;      |
//|   no successful rename, no execution, ever                        |
//| - an answer is written once and never overwritten                 |
//| - used ids must be readable (exec\done.txt) or nothing is executed |
//+------------------------------------------------------------------+
#property copyright "trading-bot"
#property version   "2.00"
#property strict

input long   InpMagic          = 20261124;            // magic number of bot positions
input string InpSymbols        = "XAUUSDm,EURUSDm,BTCUSDm";   // allowed symbols (BTCUSDm: weekend pipeline test, 2026-11-28)
input double InpMaxLots        = 1.0;                 // max volume per order
input int    InpMaxPositions   = 2;                   // max open bot positions
input double InpBackstopPct    = 12.0;                // close all if equity drops this % below peak
input int    InpResetCode      = 0;                   // to clear a tripped backstop: enter a NEW number (one-shot)
input int    InpPollMs         = 200;                 // request polling (ms)
input int    InpDeviationPts   = 30;                  // max slippage for instant execution symbols

#define REQ_DIR  "exec\\req\\"
#define RESP_DIR "exec\\resp\\"
#define CLAIM_DIR "exec\\claimed\\"
#define LOCK_FILE "exec\\executor.lock"
#define DONE_FILE "exec\\done.txt"
#define HB_FILE   "exec\\heartbeat.json"
#define GV_PEAK  "tbot_exec_peak_equity"
#define GV_TRIP  "tbot_exec_backstop_tripped"
#define GV_RESET "tbot_exec_last_reset_code"
#define EXEC_PROTOCOL 2 // bot/live/trader.py refuses to send orders to an EA that does not report this
#define SEARCH_DAYS 3   // how far back settle / duplicate checks look for an id in the deal history
#define OPEN_TOKENS 9   // "open" + 8 arguments; bot/live/trader.py OPEN_TOKENS must match (contract test)

string   g_done[];          // used signal IDs, and "ID!" once handed to OrderSend (persisted in DONE_FILE)
int      g_lock = INVALID_HANDLE;   // LOCK_FILE, held open by the one instance that executes requests
bool     g_ready = false;           // this instance holds the lock AND has read every used ID
bool     g_told = false;            // the reason for waiting was printed
datetime g_last_hb = 0;

//--- JSON helpers ----------------------------------------------------
string Esc(string s) { StringReplace(s, "\\", "\\\\"); StringReplace(s, "\"", "\\\""); StringReplace(s, "\n", " "); StringReplace(s, "\r", " "); return s; }
string Q(const string s)                  { return "\"" + Esc(s) + "\""; }
string KV(const string k, const string v) { return Q(k) + ":" + v; }
string KS(const string k, const string v) { return KV(k, Q(v)); }
string KD(const string k, const double v, const int d = 8) { return KV(k, DoubleToString(v, d)); }
string KI(const string k, const long v)   { return KV(k, IntegerToString(v)); }
string KB(const string k, const bool v)   { return KV(k, v ? "true" : "false"); }
string Err(const string id, const string msg) { return "{" + KS("id", id) + "," + KB("ok", false) + "," + KS("error", msg) + "}"; }

bool IsDemo() { return AccountInfoInteger(ACCOUNT_TRADE_MODE) == ACCOUNT_TRADE_MODE_DEMO; }

bool Allowed(const string sym)
  {
   string list[];
   int n = StringSplit(InpSymbols, ',', list);
   for(int i = 0; i < n; i++)
     {
      string s = list[i];
      StringTrimLeft(s);
      StringTrimRight(s);
      if(s == sym)
         return true;
     }
   return false;
  }

bool ValidId(const string id)
  {
   int n = StringLen(id);
   if(n < 1 || n > 16)
      return false;
   for(int i = 0; i < n; i++)
     {
      ushort c = StringGetCharacter(id, i);
      if(!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')))
         return false;
     }
   return true;
  }

bool Used(const string id)
  {
   for(int i = ArraySize(g_done) - 1; i >= 0; i--)
      if(g_done[i] == id)
         return true;
   return false;
  }

bool MarkUsed(const string id)
  {
   int n = ArraySize(g_done);
   ArrayResize(g_done, n + 1);
   g_done[n] = id;
   int h = FileOpen(DONE_FILE, FILE_READ | FILE_WRITE | FILE_TXT | FILE_ANSI);
   if(h == INVALID_HANDLE)
      return false;                      // caller must refuse: the id could be reused after a restart
   FileSeek(h, 0, SEEK_END);
   uint written = FileWriteString(h, "\n" + id + "\n");   // leading newline: a line torn by a power cut stays alone
   FileFlush(h);
   FileClose(h);
   return written >= (uint)StringLen(id) + 2;
  }

// false: the used ids exist but cannot be read, so this instance must not execute anything
bool LoadUsed()
  {
   ArrayResize(g_done, 0);
   if(!FileIsExist(DONE_FILE))
      return true;
   int h = FileOpen(DONE_FILE, FILE_READ | FILE_TXT | FILE_ANSI);
   if(h == INVALID_HANDLE)
      return false;
   while(!FileIsEnding(h))
     {
      string s = FileReadString(h);
      StringTrimRight(s);
      if(StringLen(s) > 0)
        {
         int n = ArraySize(g_done);
         ArrayResize(g_done, n + 1);
         g_done[n] = s;
        }
     }
   FileClose(h);
   return true;
  }

// true only for the single instance that may execute requests. The lock file is opened WITHOUT sharing
// and kept open: Windows refuses a second open, and frees it if MT5 ends in any way.
bool Ready()
  {
   if(g_lock == INVALID_HANDLE)
      g_lock = FileOpen(LOCK_FILE, FILE_READ | FILE_WRITE | FILE_BIN);
   if(g_lock != INVALID_HANDLE && !g_ready)
      g_ready = LoadUsed();
   if(!g_ready && !g_told)
     {
      g_told = true;
      Alert(g_lock == INVALID_HANDLE ? "ExecutorEA is waiting: it already runs on another chart. Remove one of them."
                                     : "ExecutorEA is waiting: exec/done.txt cannot be read.");
     }
   if(g_ready && g_told)
     {
      g_told = false;
      Print("ExecutorEA: now executing requests on this chart");
     }
   return g_ready;
  }

ENUM_ORDER_TYPE_FILLING Filling(const string sym)
  {
   long f = SymbolInfoInteger(sym, SYMBOL_FILLING_MODE);
   if((f & SYMBOL_FILLING_FOK) == SYMBOL_FILLING_FOK)
      return ORDER_FILLING_FOK;
   if((f & SYMBOL_FILLING_IOC) == SYMBOL_FILLING_IOC)
      return ORDER_FILLING_IOC;
   return ORDER_FILLING_RETURN;
  }

// open bot positions PLUS pending bot orders (a "placed" order is exposure until it resolves)
int BotPositions()
  {
   int n = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong t = PositionGetTicket(i);
      if(t != 0 && PositionGetInteger(POSITION_MAGIC) == InpMagic)
         n++;
     }
   for(int i = OrdersTotal() - 1; i >= 0; i--)
     {
      ulong t = OrderGetTicket(i);
      if(t != 0 && OrderGetInteger(ORDER_MAGIC) == InpMagic)
         n++;
     }
   return n;
  }

// What MT5 knows about signal id: open position, pending order, deals. False: history unavailable.
bool FindInMT5(const string id, ulong &position, int &pending, int &deals)
  {
   position = 0;
   pending = 0;
   deals = 0;
   if(!TerminalInfoInteger(TERMINAL_CONNECTED))
      return false;
   string prefix = "b:" + id + ":";
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong t = PositionGetTicket(i);
      if(t != 0 && PositionGetInteger(POSITION_MAGIC) == InpMagic && StringFind(PositionGetString(POSITION_COMMENT), prefix) == 0)
         position = t;
     }
   for(int i = OrdersTotal() - 1; i >= 0; i--)
     {
      ulong t = OrderGetTicket(i);
      if(t != 0 && OrderGetInteger(ORDER_MAGIC) == InpMagic && StringFind(OrderGetString(ORDER_COMMENT), prefix) == 0)
         pending++;
     }
   datetime now = TimeTradeServer();
   if(!HistorySelect(now - SEARCH_DAYS * 86400, now + 86400))
      return false;
   for(int i = HistoryDealsTotal() - 1; i >= 0; i--)
     {
      ulong t = HistoryDealGetTicket(i);
      if(t == 0)
         return false;
      if(HistoryDealGetInteger(t, DEAL_MAGIC) == InpMagic && StringFind(HistoryDealGetString(t, DEAL_COMMENT), prefix) == 0)
         deals++;
     }
   return true;
  }

bool Tripped() { return GlobalVariableCheck(GV_TRIP) && GlobalVariableGet(GV_TRIP) > 0; }

bool Success(const uint rc)
  {
   return rc == TRADE_RETCODE_DONE || rc == TRADE_RETCODE_DONE_PARTIAL || rc == TRADE_RETCODE_PLACED;
  }

//--- closing -----------------------------------------------------------
bool ClosePosition(const ulong ticket, string &why)
  {
   if(!IsDemo())
     { why = "REFUSED: not a demo account"; return false; }
   if(!PositionSelectByTicket(ticket))
     { why = "no such position"; return false; }
   if(PositionGetInteger(POSITION_MAGIC) != InpMagic)
     { why = "not a bot position"; return false; }
   string sym = PositionGetString(POSITION_SYMBOL);
   MqlTradeRequest rq;
   MqlTradeResult  rs;
   ZeroMemory(rq);
   ZeroMemory(rs);
   bool is_buy = PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY;
   rq.action    = TRADE_ACTION_DEAL;
   rq.position  = ticket;
   rq.symbol    = sym;
   rq.volume    = PositionGetDouble(POSITION_VOLUME);
   rq.type      = is_buy ? ORDER_TYPE_SELL : ORDER_TYPE_BUY;
   rq.price     = is_buy ? SymbolInfoDouble(sym, SYMBOL_BID) : SymbolInfoDouble(sym, SYMBOL_ASK);
   rq.deviation = InpDeviationPts;
   rq.magic     = InpMagic;
   rq.type_filling = Filling(sym);
   if(!OrderSend(rq, rs) || rs.retcode != TRADE_RETCODE_DONE)   // "placed" or "partial" is not closed
     { why = "not closed: retcode " + IntegerToString(rs.retcode) + " " + rs.comment; return false; }
   why = "closed at " + DoubleToString(rs.price, (int)SymbolInfoInteger(sym, SYMBOL_DIGITS));
   return true;
  }

bool RemoveOrder(const ulong ticket, string &why)
  {
   if(!IsDemo())
     { why = "REFUSED: not a demo account"; return false; }
   if(!OrderSelect(ticket))
     { why = "no such order"; return false; }
   if(OrderGetInteger(ORDER_MAGIC) != InpMagic)
     { why = "not a bot order"; return false; }
   MqlTradeRequest rq;
   MqlTradeResult  rs;
   ZeroMemory(rq);
   ZeroMemory(rs);
   rq.action = TRADE_ACTION_REMOVE;
   rq.order  = ticket;
   if(!OrderSend(rq, rs) || !Success(rs.retcode))
     { why = "remove retcode " + IntegerToString(rs.retcode) + " " + rs.comment; return false; }
   why = "order removed";
   return true;
  }

int CancelBotOrders(const string reason, const bool only_stale)
  {
   int removed = 0;
   datetime now_server = TimeTradeServer(), now_gmt = TimeGMT();
   for(int i = OrdersTotal() - 1; i >= 0; i--)
     {
      ulong t = OrderGetTicket(i);
      if(t == 0 || OrderGetInteger(ORDER_MAGIC) != InpMagic)
         continue;
      if(only_stale)
        {
         bool old_order = now_server - (datetime)OrderGetInteger(ORDER_TIME_SETUP) > 60;
         string parts[];
         datetime deadline = 0;
         if(StringSplit(OrderGetString(ORDER_COMMENT), ':', parts) == 3 && parts[0] == "b")
            deadline = (datetime)StringToInteger(parts[2]);
         if(!old_order && deadline > 0 && now_gmt < deadline)
            continue;
        }
      string why;
      if(RemoveOrder(t, why))
         removed++;
      Print("ExecutorEA cancel order (", reason, ") ticket ", t, ": ", why);
     }
   return removed;
  }

int CloseAll(const string reason)
  {
   CancelBotOrders(reason, false);        // pending orders first, so none can fill afterwards
   int closed = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong t = PositionGetTicket(i);
      if(t == 0 || PositionGetInteger(POSITION_MAGIC) != InpMagic)
         continue;
      string why;
      if(ClosePosition(t, why))
         closed++;
      Print("ExecutorEA close-all (", reason, ") ticket ", t, ": ", why);
     }
   return closed;
  }

//--- deadlines, stop-loss watchdog and backstop -------------------------
void EnforceDeadlines()
  {
   // a market order should never stay pending: cancel bot orders older than 60 s or past deadline
   CancelBotOrders("stale or past deadline", true);
   datetime now = TimeGMT();
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong t = PositionGetTicket(i);
      if(t == 0 || PositionGetInteger(POSITION_MAGIC) != InpMagic)
         continue;
      if(PositionGetDouble(POSITION_SL) <= 0.0)            // stop removed: never hold it unprotected
        {
         string why;
         ClosePosition(t, why);
         Print("ExecutorEA closed ticket ", t, " because it had NO stop-loss: ", why);
         continue;
        }
      string c = PositionGetString(POSITION_COMMENT);     // "b:<id>:<deadline_utc>"
      string parts[];
      datetime deadline = 0;
      if(StringSplit(c, ':', parts) == 3 && parts[0] == "b")
         deadline = (datetime)StringToInteger(parts[2]);
      if(deadline <= 0)                                    // unreadable deadline: fail closed
        {
         string why;
         ClosePosition(t, why);
         Print("ExecutorEA closed ticket ", t, " because its deadline is unreadable (comment '", c, "'): ", why);
         continue;
        }
      if(now >= deadline)
        {
         string why;
         ClosePosition(t, why);
         Print("ExecutorEA deadline close ticket ", t, ": ", why);
        }
     }
  }

void Backstop()
  {
   double eq = AccountInfoDouble(ACCOUNT_EQUITY);
   double peak = GlobalVariableCheck(GV_PEAK) ? GlobalVariableGet(GV_PEAK) : eq;
   if(eq > peak)
      peak = eq;
   GlobalVariableSet(GV_PEAK, peak);
   if(!Tripped() && eq <= peak * (1.0 - InpBackstopPct / 100.0))
     {
      GlobalVariableSet(GV_TRIP, 1);
      Print("ExecutorEA BACKSTOP: equity ", eq, " <= ", peak * (1.0 - InpBackstopPct / 100.0), "; closing all, opens refused");
     }
   // while tripped, keep cancelling/closing on EVERY tick until no bot order or position is left
   if(Tripped() && BotPositions() > 0)
      CloseAll("backstop (enforcing flat)");
  }

//--- orders -------------------------------------------------------------
string DoOpen(const string &p[], const int n)
  {
   if(n != OPEN_TOKENS)
      return Err(n > 1 ? p[1] : "", "usage: open ID SYMBOL buy|sell VOLUME SL TP EXPIRY_UTC DEADLINE_UTC");
   string id = p[1], sym = p[2], side = p[3];
   double vol = StringToDouble(p[4]), sl = StringToDouble(p[5]), tp = StringToDouble(p[6]);
   datetime expiry = (datetime)StringToInteger(p[7]), deadline = (datetime)StringToInteger(p[8]);
   if(!ValidId(id))                       return Err(id, "bad id (1-16 letters/digits)");
   if(Used(id))                           return Err(id, "duplicate id: already processed");
   if(!MarkUsed(id))                      return Err(id, "cannot persist signal id (exec\\done.txt): refused");
   if(!IsDemo())                          return Err(id, "REFUSED: not a demo account");
   ulong known = 0;
   int pending = 0, deals = 0;
   if(!FindInMT5(id, known, pending, deals)) return Err(id, "MT5 is not connected or its history is unavailable");
   if(known != 0 || pending > 0 || deals > 0) return Err(id, "duplicate id: MT5 already has this order");
   if(Tripped())                          return Err(id, "REFUSED: equity backstop tripped");
   if(!TerminalInfoInteger(TERMINAL_TRADE_ALLOWED) || !MQLInfoInteger(MQL_TRADE_ALLOWED))
      return Err(id, "Algo Trading is disabled in MT5");
   if(!Allowed(sym))                      return Err(id, "symbol not allowed: " + sym);
   if(side != "buy" && side != "sell")    return Err(id, "side must be buy or sell");
   datetime now = TimeGMT();
   if(now > expiry)                       return Err(id, "expired signal");
   if(deadline <= now)                    return Err(id, "deadline already passed");
   if(BotPositions() >= InpMaxPositions)  return Err(id, "max open positions reached");
   if(!SymbolSelect(sym, true))           return Err(id, "symbol unavailable");
   double vmin = SymbolInfoDouble(sym, SYMBOL_VOLUME_MIN), vstep = SymbolInfoDouble(sym, SYMBOL_VOLUME_STEP);
   vol = MathFloor(vol / vstep + 1e-9) * vstep;
   if(vol < vmin)                         return Err(id, "volume below minimum");
   if(vol > InpMaxLots)                   return Err(id, "volume above InpMaxLots");
   int d = (int)SymbolInfoInteger(sym, SYMBOL_DIGITS);
   double pt = SymbolInfoDouble(sym, SYMBOL_POINT);
   double bid = SymbolInfoDouble(sym, SYMBOL_BID), ask = SymbolInfoDouble(sym, SYMBOL_ASK);
   double min_dist = (double)SymbolInfoInteger(sym, SYMBOL_TRADE_STOPS_LEVEL) * pt;
   bool buy = side == "buy";
   sl = NormalizeDouble(sl, d);
   tp = tp > 0 ? NormalizeDouble(tp, d) : 0.0;
   if(sl <= 0)                            return Err(id, "stop-loss is mandatory");
   if(buy  && sl >= bid - min_dist)       return Err(id, "stop-loss must be below bid (minus stops level)");
   if(!buy && sl <= ask + min_dist)       return Err(id, "stop-loss must be above ask (plus stops level)");
   if(tp > 0 && buy  && tp <= bid + min_dist) return Err(id, "take-profit must be above bid");
   if(tp > 0 && !buy && tp >= ask - min_dist) return Err(id, "take-profit must be below ask");
   MqlTradeRequest rq;
   MqlTradeResult  rs;
   ZeroMemory(rq);
   ZeroMemory(rs);
   rq.action       = TRADE_ACTION_DEAL;
   rq.symbol       = sym;
   rq.volume       = vol;
   rq.type         = buy ? ORDER_TYPE_BUY : ORDER_TYPE_SELL;
   rq.price        = buy ? ask : bid;
   rq.sl           = sl;
   rq.tp           = tp;
   rq.deviation    = InpDeviationPts;
   rq.magic        = InpMagic;
   rq.comment      = "b:" + id + ":" + IntegerToString((long)deadline);
   rq.type_filling = Filling(sym);
   if(!MarkUsed(id + "!"))                return Err(id, "cannot persist that the order is being sent: refused");
   ulong t0 = GetMicrosecondCount();
   bool sent = OrderSend(rq, rs);
   double ms = (GetMicrosecondCount() - t0) / 1000.0;
   if(!sent || !Success(rs.retcode))
      return "{" + KS("id", id) + "," + KB("ok", false) + "," + KS("error", "order rejected: " + rs.comment) + ","
             + KI("retcode", rs.retcode) + "," + KD("send_ms", ms, 1) + "}";
   return "{" + KS("id", id) + "," + KB("ok", true) + "," + KI("retcode", rs.retcode) + ","
          + KB("partial", rs.retcode == TRADE_RETCODE_DONE_PARTIAL) + "," + KB("placed_only", rs.retcode == TRADE_RETCODE_PLACED) + ","
          + KI("order", (long)rs.order) + "," + KI("deal", (long)rs.deal) + ","
          + KS("symbol", sym) + "," + KS("side", side) + "," + KD("volume", rs.volume, 2) + ","
          + KD("requested_price", rq.price, d) + "," + KD("fill_price", rs.price, d) + ","
          + KD("bid_at_send", bid, d) + "," + KD("ask_at_send", ask, d) + ","
          + KD("sl", sl, d) + "," + KD("tp", tp, d) + "," + KI("deadline_utc", (long)deadline) + ","
          + KD("send_ms", ms, 1) + "," + KS("server_time", TimeToString(TimeTradeServer(), TIME_DATE | TIME_SECONDS)) + "}";
  }

string Dispatch(const string line)
  {
   string s = line;
   StringTrimLeft(s);
   StringTrimRight(s);
   string p[];
   int n = StringSplit(s, ' ', p);
   if(n < 2)
      return Err("", "empty or malformed request");
   if(p[0] == "open")
      return DoOpen(p, n);
   if(p[0] == "close" && n == 3)
     {
      if(!ValidId(p[1]) || Used(p[1]))
         return Err(p[1], "bad or duplicate id");
      MarkUsed(p[1]);                    // closing twice is harmless; never block a close
      string why;
      bool ok = ClosePosition((ulong)StringToInteger(p[2]), why);
      return "{" + KS("id", p[1]) + "," + KB("ok", ok) + "," + KS(ok ? "result" : "error", why) + "}";
     }
   if(p[0] == "closeall" && n == 2)
     {
      if(!ValidId(p[1]) || Used(p[1]))
         return Err(p[1], "bad or duplicate id");
      MarkUsed(p[1]);
      int c = CloseAll("bot request");
      return "{" + KS("id", p[1]) + "," + KB("ok", true) + "," + KI("closed", c) + "," + KI("still_open", BotPositions()) + "}";
     }
   if(p[0] == "settle" && n == 2)
     {
      // after this answer, an open request with this id can never be executed any more
      if(!ValidId(p[1]))
         return Err(p[1], "bad id");
      bool used = Used(p[1]), sent = Used(p[1] + "!");
      if(!used && !MarkUsed(p[1]))
         return Err(p[1], "cannot persist signal id (exec\\done.txt)");
      ulong position = 0;
      int pending = 0, deals = 0;
      if(!FindInMT5(p[1], position, pending, deals))
         return Err(p[1], "MT5 is not connected or its history is unavailable");
      return "{" + KS("id", p[1]) + "," + KB("ok", true) + "," + KB("was_used", used) + "," + KB("sent", sent) + ","
             + KI("position", (long)position) + "," + KI("pending", pending) + "," + KI("deals", deals) + "}";
     }
   return Err(p[1], "unknown command " + p[0]);
  }

//--- plumbing -------------------------------------------------------------
bool WriteAtomic(const string path, const string text)
  {
   string tmp = path + ".tmp";
   int h = FileOpen(tmp, FILE_WRITE | FILE_TXT | FILE_ANSI);
   if(h == INVALID_HANDLE)
      return false;
   FileWriteString(h, text);
   FileClose(h);
   return FileMove(tmp, 0, path, FILE_REWRITE);
  }

// one answer per request: written completely, then renamed into place; an existing answer is never replaced
bool WriteAnswer(const string rid, const string text)
  {
   string path = RESP_DIR + rid + ".json", tmp = RESP_DIR + rid + ".tmp";
   for(int i = 0; i < 5; i++)
     {
      if(FileIsExist(path))
         return false;
      int h = FileOpen(tmp, FILE_WRITE | FILE_TXT | FILE_ANSI);
      if(h != INVALID_HANDLE)
        {
         bool whole = FileWriteString(h, text) >= (uint)StringLen(text);
         FileFlush(h);
         FileClose(h);
         if(whole && FileMove(tmp, 0, path, 0))
            return true;
        }
      Sleep(20);
     }
   FileDelete(tmp);
   return false;
  }

// Claim, read, execute, answer. Without a successful claim nothing is executed.
void Process(const string name)
  {
   string rid = StringSubstr(name, 0, StringLen(name) - 4);
   string claim = CLAIM_DIR + name;
   if(FileIsExist(claim) || !FileMove(REQ_DIR + name, 0, claim, 0))
      return;
   int h = FileOpen(claim, FILE_READ | FILE_TXT | FILE_ANSI);
   if(h == INVALID_HANDLE)
     {
      Print("ExecutorEA: claimed ", name, " but cannot read it; not executed");
      WriteAnswer(rid, Err("", "request claimed but unreadable: not executed"));
      return;                            // the claim stays, so it is never tried again
     }
   string line = FileReadString(h);
   FileClose(h);
   string answer = Dispatch(line);
   bool written = WriteAnswer(rid, answer);
   Print("ExecutorEA ", line, " -> ", answer, written ? "" : "  (ANSWER NOT WRITTEN)");
   if(written && !FileIsExist(REQ_DIR + name))
      FileDelete(claim);                 // otherwise it stays, so this request can never be claimed again
  }

void Heartbeat()
  {
   datetime now = TimeLocal();
   if(now == g_last_hb)
      return;
   g_last_hb = now;
   WriteAtomic(HB_FILE, "{" + KS("gmt_time", TimeToString(TimeGMT(), TIME_DATE | TIME_SECONDS)) + ","
               + KB("demo", IsDemo()) + "," + KB("algo_trading", TerminalInfoInteger(TERMINAL_TRADE_ALLOWED) && MQLInfoInteger(MQL_TRADE_ALLOWED)) + ","
               // diagnostics (read-only): which permission is missing when algo_trading is false
               + KB("terminal_algo_button", (bool)TerminalInfoInteger(TERMINAL_TRADE_ALLOWED)) + ","
               + KB("ea_allow_algo", (bool)MQLInfoInteger(MQL_TRADE_ALLOWED)) + ","
               + KB("account_trade_allowed", (bool)AccountInfoInteger(ACCOUNT_TRADE_ALLOWED)) + ","
               + KB("account_expert_allowed", (bool)AccountInfoInteger(ACCOUNT_TRADE_EXPERT)) + ","
               + KB("backstop_tripped", Tripped()) + "," + KI("bot_positions", BotPositions()) + ","
               + KI("protocol", EXEC_PROTOCOL) + "," + KI("magic", InpMagic) + "}");
  }

int OnInit()
  {
   if(!IsDemo())
     {
      Alert("ExecutorEA refuses to run: this is not a DEMO account.");
      return INIT_FAILED;
     }
   // one-shot reset: only a code different from the last one used clears the backstop,
   // so leaving the input set does not reset it again on every restart
   double last_code = GlobalVariableCheck(GV_RESET) ? GlobalVariableGet(GV_RESET) : 0;
   if(InpResetCode > 0 && (double)InpResetCode != last_code)
     {
      GlobalVariableDel(GV_TRIP);
      GlobalVariableDel(GV_PEAK);
      GlobalVariableSet(GV_RESET, InpResetCode);
      Print("ExecutorEA: backstop reset by user (code ", InpResetCode, ")");
     }
   FolderCreate("exec");
   FolderCreate("exec\\req");
   FolderCreate("exec\\resp");
   FolderCreate("exec\\claimed");
   if(!EventSetMillisecondTimer(MathMax(50, InpPollMs)))
      return INIT_FAILED;
   Print("ExecutorEA started (DEMO only). magic=", InpMagic, " symbols=", InpSymbols, " max lots=", InpMaxLots);
   return INIT_SUCCEEDED;
  }

void OnDeinit(const int reason)
  {
   EventKillTimer();
   if(g_lock != INVALID_HANDLE)          // only the instance that wrote the heartbeat removes it
     {
      if(g_ready)
         FileDelete(HB_FILE);
      FileClose(g_lock);
     }
   g_lock = INVALID_HANDLE;
   g_ready = false;
  }

void OnTimer()
  {
   bool ready = Ready();
   if(ready)
      Heartbeat();
   Backstop();                           // protective: every instance keeps enforcing these,
   EnforceDeadlines();                   // also while it waits for the lock
   if(!ready)
      return;
   string names[];
   int n = 0;
   string name;
   long fh = FileFindFirst(REQ_DIR + "*.req", name);
   if(fh != INVALID_HANDLE)
     {
      do { ArrayResize(names, n + 1); names[n++] = name; }
      while(FileFindNext(fh, name) && n < 50);
      FileFindClose(fh);
     }
   for(int i = 0; i < n; i++)
      Process(names[i]);
  }
//+------------------------------------------------------------------+
