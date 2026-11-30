//+------------------------------------------------------------------+
//| BridgeEA.mq5  (read-only)                                         |
//| File bridge between MT5 and the Linux trading bot / MCP server.   |
//|                                                                  |
//| The client writes MQL5\Files\bridge\req\<id>.req containing one  |
//| line "command arg1 arg2 ...". The EA answers in                   |
//| MQL5\Files\bridge\resp\<id>.json (written as .tmp, then moved).   |
//| It also refreshes MQL5\Files\bridge\heartbeat.json every second.  |
//|                                                                  |
//| READ-ONLY BY CONSTRUCTION: this file contains no OrderSend /      |
//| CTrade / position-modifying call. It cannot trade. It never       |
//| reports the account login, name or password.                      |
//|                                                                  |
//| Commands: ping | account | quote SYM | spec SYM | positions |     |
//|           orders | history DAYS | rates SYM TF COUNT              |
//+------------------------------------------------------------------+
#property copyright "trading-bot"
#property version   "1.00"
#property strict

input int InpPollMs = 200;   // how often to look for requests (ms)

#define REQ_DIR   "bridge\\req\\"
#define RESP_DIR  "bridge\\resp\\"
#define MAX_ROWS  1000
#define MAX_BARS  10000

datetime g_last_heartbeat = 0;

//--- JSON helpers ----------------------------------------------------
string Esc(string s)
  {
   StringReplace(s, "\\", "\\\\");
   StringReplace(s, "\"", "\\\"");
   StringReplace(s, "\r", " ");
   StringReplace(s, "\n", " ");
   StringReplace(s, "\t", " ");
   return s;
  }
string Q(const string s)                  { return "\"" + Esc(s) + "\""; }
string KV(const string k, const string v) { return Q(k) + ":" + v; }
string KS(const string k, const string v) { return KV(k, Q(v)); }
string KD(const string k, const double v, const int digits = 10) { return KV(k, DoubleToString(v, digits)); }
string KI(const string k, const long v)   { return KV(k, IntegerToString(v)); }
string KB(const string k, const bool v)   { return KV(k, v ? "true" : "false"); }
string TS(const datetime t)               { return TimeToString(t, TIME_DATE | TIME_SECONDS); }
string Err(const string msg)              { return "{" + KS("error", msg) + "}"; }

bool ValidSymbol(const string sym)
  {
   if(StringLen(sym) == 0 || StringLen(sym) > 32)
      return false;
   return SymbolSelect(sym, true);
  }

int ServerGmtOffsetMin()
  {
   return (int)MathRound((double)(TimeTradeServer() - TimeGMT()) / 1800.0) * 30;
  }

//--- commands --------------------------------------------------------
string CmdPing()
  {
   return "{" + KB("ok", true) + "," + KS("server_time", TS(TimeTradeServer())) + ","
          + KS("gmt_time", TS(TimeGMT())) + "," + KI("server_gmt_offset_minutes", ServerGmtOffsetMin()) + ","
          + KB("connected", (bool)TerminalInfoInteger(TERMINAL_CONNECTED)) + ","
          + KD("ping_ms", TerminalInfoInteger(TERMINAL_PING_LAST) / 1000.0, 1) + ","
          + KI("build", TerminalInfoInteger(TERMINAL_BUILD)) + ","
          + KS("bridge", "read-only") + "}";
  }

string CmdAccount()
  {
   return "{" + KS("server", AccountInfoString(ACCOUNT_SERVER)) + ","
          + KS("company", AccountInfoString(ACCOUNT_COMPANY)) + ","
          + KS("currency", AccountInfoString(ACCOUNT_CURRENCY)) + ","
          + KS("trade_mode", EnumToString((ENUM_ACCOUNT_TRADE_MODE)AccountInfoInteger(ACCOUNT_TRADE_MODE))) + ","
          + KS("margin_mode", EnumToString((ENUM_ACCOUNT_MARGIN_MODE)AccountInfoInteger(ACCOUNT_MARGIN_MODE))) + ","
          + KI("leverage", AccountInfoInteger(ACCOUNT_LEVERAGE)) + ","
          + KD("balance", AccountInfoDouble(ACCOUNT_BALANCE), 2) + ","
          + KD("equity", AccountInfoDouble(ACCOUNT_EQUITY), 2) + ","
          + KD("profit", AccountInfoDouble(ACCOUNT_PROFIT), 2) + ","
          + KD("margin", AccountInfoDouble(ACCOUNT_MARGIN), 2) + ","
          + KD("margin_free", AccountInfoDouble(ACCOUNT_MARGIN_FREE), 2) + ","
          + KD("margin_level_pct", AccountInfoDouble(ACCOUNT_MARGIN_LEVEL), 2) + ","
          + KD("margin_call_level", AccountInfoDouble(ACCOUNT_MARGIN_SO_CALL), 2) + ","
          + KD("stop_out_level", AccountInfoDouble(ACCOUNT_MARGIN_SO_SO), 2) + "}";
  }

string CmdQuote(const string sym)
  {
   if(!ValidSymbol(sym))
      return Err("unknown symbol " + sym);
   MqlTick t;
   if(!SymbolInfoTick(sym, t))
      return Err("no tick for " + sym);
   int d = (int)SymbolInfoInteger(sym, SYMBOL_DIGITS);
   return "{" + KS("symbol", sym) + "," + KD("bid", t.bid, d) + "," + KD("ask", t.ask, d) + ","
          + KD("spread", t.ask - t.bid, d) + "," + KS("time_server", TS(t.time)) + ","
          + KI("time_msc", t.time_msc) + "," + KI("server_gmt_offset_minutes", ServerGmtOffsetMin()) + "}";
  }

string Sessions(const string sym)
  {
   string days[7] = {"sun", "mon", "tue", "wed", "thu", "fri", "sat"};
   string out = "{";
   for(int d = 0; d < 7; d++)
     {
      string list = "[";
      datetime from, to;
      for(uint i = 0; i < 10; i++)
        {
         if(!SymbolInfoSessionTrade(sym, (ENUM_DAY_OF_WEEK)d, i, from, to))
            break;
         int a = (int)from, b = (int)to;
         list += (i > 0 ? "," : "") + "[" + Q(StringFormat("%02d:%02d", a / 3600, (a % 3600) / 60)) + ","
                 + Q(StringFormat("%02d:%02d", b / 3600, (b % 3600) / 60)) + "]";
        }
      out += (d > 0 ? "," : "") + KV(days[d], list + "]");
     }
   return out + "}";
  }

string CmdSpec(const string sym)
  {
   if(!ValidSymbol(sym))
      return Err("unknown symbol " + sym);
   return "{" + KS("symbol", sym) + ","
          + KS("description", SymbolInfoString(sym, SYMBOL_DESCRIPTION)) + ","
          + KD("contract_size", SymbolInfoDouble(sym, SYMBOL_TRADE_CONTRACT_SIZE)) + ","
          + KI("digits", SymbolInfoInteger(sym, SYMBOL_DIGITS)) + ","
          + KD("point", SymbolInfoDouble(sym, SYMBOL_POINT)) + ","
          + KD("tick_size", SymbolInfoDouble(sym, SYMBOL_TRADE_TICK_SIZE)) + ","
          + KD("tick_value", SymbolInfoDouble(sym, SYMBOL_TRADE_TICK_VALUE)) + ","
          + KD("volume_min", SymbolInfoDouble(sym, SYMBOL_VOLUME_MIN)) + ","
          + KD("volume_step", SymbolInfoDouble(sym, SYMBOL_VOLUME_STEP)) + ","
          + KD("volume_max", SymbolInfoDouble(sym, SYMBOL_VOLUME_MAX)) + ","
          + KI("stops_level_points", SymbolInfoInteger(sym, SYMBOL_TRADE_STOPS_LEVEL)) + ","
          + KI("freeze_level_points", SymbolInfoInteger(sym, SYMBOL_TRADE_FREEZE_LEVEL)) + ","
          + KS("profit_currency", SymbolInfoString(sym, SYMBOL_CURRENCY_PROFIT)) + ","
          + KS("margin_currency", SymbolInfoString(sym, SYMBOL_CURRENCY_MARGIN)) + ","
          + KS("calc_mode", EnumToString((ENUM_SYMBOL_CALC_MODE)SymbolInfoInteger(sym, SYMBOL_TRADE_CALC_MODE))) + ","
          + KS("trade_mode", EnumToString((ENUM_SYMBOL_TRADE_MODE)SymbolInfoInteger(sym, SYMBOL_TRADE_MODE))) + ","
          + KD("swap_long", SymbolInfoDouble(sym, SYMBOL_SWAP_LONG)) + ","
          + KD("swap_short", SymbolInfoDouble(sym, SYMBOL_SWAP_SHORT)) + ","
          + KI("spread_now_points", SymbolInfoInteger(sym, SYMBOL_SPREAD)) + ","
          + KV("trade_sessions_server_time", Sessions(sym)) + "}";
  }

string CmdPositions()
  {
   string rows = "";
   int n = PositionsTotal();
   for(int i = 0; i < n && i < MAX_ROWS; i++)
     {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0)
         continue;
      string sym = PositionGetString(POSITION_SYMBOL);
      int d = (int)SymbolInfoInteger(sym, SYMBOL_DIGITS);
      rows += (StringLen(rows) ? "," : "") + "{" + KI("ticket", (long)ticket) + "," + KS("symbol", sym) + ","
              + KS("type", PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY ? "buy" : "sell") + ","
              + KD("volume", PositionGetDouble(POSITION_VOLUME), 2) + ","
              + KD("price_open", PositionGetDouble(POSITION_PRICE_OPEN), d) + ","
              + KD("sl", PositionGetDouble(POSITION_SL), d) + "," + KD("tp", PositionGetDouble(POSITION_TP), d) + ","
              + KD("price_current", PositionGetDouble(POSITION_PRICE_CURRENT), d) + ","
              + KD("profit", PositionGetDouble(POSITION_PROFIT), 2) + ","
              + KD("swap", PositionGetDouble(POSITION_SWAP), 2) + ","
              + KS("time_server", TS((datetime)PositionGetInteger(POSITION_TIME))) + ","
              + KI("magic", PositionGetInteger(POSITION_MAGIC)) + ","
              + KS("comment", PositionGetString(POSITION_COMMENT)) + "}";
     }
   return "{" + KI("count", n) + "," + KV("positions", "[" + rows + "]") + "}";
  }

string CmdOrders()
  {
   string rows = "";
   int n = OrdersTotal();
   for(int i = 0; i < n && i < MAX_ROWS; i++)
     {
      ulong ticket = OrderGetTicket(i);
      if(ticket == 0)
         continue;
      string sym = OrderGetString(ORDER_SYMBOL);
      int d = (int)SymbolInfoInteger(sym, SYMBOL_DIGITS);
      rows += (StringLen(rows) ? "," : "") + "{" + KI("ticket", (long)ticket) + "," + KS("symbol", sym) + ","
              + KS("type", EnumToString((ENUM_ORDER_TYPE)OrderGetInteger(ORDER_TYPE))) + ","
              + KD("volume", OrderGetDouble(ORDER_VOLUME_CURRENT), 2) + ","
              + KD("price_open", OrderGetDouble(ORDER_PRICE_OPEN), d) + ","
              + KD("sl", OrderGetDouble(ORDER_SL), d) + "," + KD("tp", OrderGetDouble(ORDER_TP), d) + ","
              + KS("time_setup_server", TS((datetime)OrderGetInteger(ORDER_TIME_SETUP))) + ","
              + KI("magic", OrderGetInteger(ORDER_MAGIC)) + "," + KS("comment", OrderGetString(ORDER_COMMENT)) + "}";
     }
   return "{" + KI("count", n) + "," + KV("orders", "[" + rows + "]") + "}";
  }

string CmdHistory(const int days)
  {
   if(days < 1 || days > 3650)
      return Err("days must be 1..3650");
   datetime to = TimeTradeServer() + 60, from = to - (datetime)days * 86400;
   if(!HistorySelect(from, to))
      return Err("HistorySelect failed");
   string rows = "";
   int n = HistoryDealsTotal(), shown = 0;
   for(int i = MathMax(0, n - MAX_ROWS); i < n; i++)
     {
      ulong t = HistoryDealGetTicket(i);
      if(t == 0)
         continue;
      shown++;
      rows += (StringLen(rows) ? "," : "") + "{" + KI("ticket", (long)t) + ","
              + KS("symbol", HistoryDealGetString(t, DEAL_SYMBOL)) + ","
              + KS("type", EnumToString((ENUM_DEAL_TYPE)HistoryDealGetInteger(t, DEAL_TYPE))) + ","
              + KS("entry", EnumToString((ENUM_DEAL_ENTRY)HistoryDealGetInteger(t, DEAL_ENTRY))) + ","
              + KD("volume", HistoryDealGetDouble(t, DEAL_VOLUME), 2) + ","
              + KD("price", HistoryDealGetDouble(t, DEAL_PRICE), 5) + ","
              + KD("profit", HistoryDealGetDouble(t, DEAL_PROFIT), 2) + ","
              + KD("commission", HistoryDealGetDouble(t, DEAL_COMMISSION), 2) + ","
              + KD("swap", HistoryDealGetDouble(t, DEAL_SWAP), 2) + ","
              + KI("position_id", HistoryDealGetInteger(t, DEAL_POSITION_ID)) + ","
              + KS("time_server", TS((datetime)HistoryDealGetInteger(t, DEAL_TIME))) + "}";
     }
   return "{" + KI("days", days) + "," + KI("total", n) + "," + KI("shown", shown) + "," + KV("deals", "[" + rows + "]") + "}";
  }

ENUM_TIMEFRAMES ParseTf(const string tf)
  {
   if(tf == "M1")  return PERIOD_M1;
   if(tf == "M5")  return PERIOD_M5;
   if(tf == "M15") return PERIOD_M15;
   if(tf == "M30") return PERIOD_M30;
   if(tf == "H1")  return PERIOD_H1;
   if(tf == "H4")  return PERIOD_H4;
   if(tf == "D1")  return PERIOD_D1;
   return PERIOD_CURRENT;
  }

string CmdRates(const string sym, const string tf, const int count)
  {
   if(!ValidSymbol(sym))
      return Err("unknown symbol " + sym);
   ENUM_TIMEFRAMES p = ParseTf(tf);
   if(p == PERIOD_CURRENT)
      return Err("timeframe must be M1, M5, M15, M30, H1, H4 or D1");
   if(count < 1 || count > MAX_BARS)
      return Err("count must be 1..10000");
   MqlRates r[];
   int got = CopyRates(sym, p, 0, count, r);
   if(got <= 0)
      return Err("no bars yet for " + sym + " " + tf + " (history still loading?)");
   int d = (int)SymbolInfoInteger(sym, SYMBOL_DIGITS);
   string rows = "";
   for(int i = 0; i < got; i++)
      rows += (i ? "," : "") + "[" + Q(TS(r[i].time)) + "," + DoubleToString(r[i].open, d) + ","
              + DoubleToString(r[i].high, d) + "," + DoubleToString(r[i].low, d) + ","
              + DoubleToString(r[i].close, d) + "," + IntegerToString(r[i].tick_volume) + ","
              + IntegerToString(r[i].spread) + "]";
   return "{" + KS("symbol", sym) + "," + KS("timeframe", tf) + ","
          + KS("columns", "time_server,open,high,low,close,tick_volume,spread_points") + ","
          + KI("server_gmt_offset_minutes", ServerGmtOffsetMin()) + "," + KV("bars", "[" + rows + "]") + "}";
  }

string Dispatch(const string line)
  {
   string p[];
   string s = line;
   StringTrimLeft(s);
   StringTrimRight(s);
   int n = StringSplit(s, ' ', p);
   if(n < 1)
      return Err("empty request");
   string c = p[0];
   if(c == "ping")      return CmdPing();
   if(c == "account")   return CmdAccount();
   if(c == "positions") return CmdPositions();
   if(c == "orders")    return CmdOrders();
   if(c == "quote")     return n >= 2 ? CmdQuote(p[1]) : Err("usage: quote SYMBOL");
   if(c == "spec")      return n >= 2 ? CmdSpec(p[1]) : Err("usage: spec SYMBOL");
   if(c == "history")   return n >= 2 ? CmdHistory((int)StringToInteger(p[1])) : Err("usage: history DAYS");
   if(c == "rates")     return n >= 4 ? CmdRates(p[1], p[2], (int)StringToInteger(p[3])) : Err("usage: rates SYMBOL TF COUNT");
   return Err("unknown command " + c + " (read-only bridge)");
  }

//--- file plumbing ---------------------------------------------------
bool WriteAtomic(const string final_path, const string text)
  {
   string tmp = final_path + ".tmp";
   int h = FileOpen(tmp, FILE_WRITE | FILE_TXT | FILE_ANSI);
   if(h == INVALID_HANDLE)
      return false;
   FileWriteString(h, text);
   FileClose(h);
   return FileMove(tmp, 0, final_path, FILE_REWRITE);
  }

void Handle(const string name)
  {
   string id = StringSubstr(name, 0, StringLen(name) - 4);   // strip ".req"
   int h = FileOpen(REQ_DIR + name, FILE_READ | FILE_TXT | FILE_ANSI);
   if(h == INVALID_HANDLE)
      return;
   string line = FileReadString(h);
   FileClose(h);
   FileDelete(REQ_DIR + name);
   WriteAtomic(RESP_DIR + id + ".json", Dispatch(line));
  }

void Heartbeat()
  {
   datetime now = TimeLocal();
   if(now == g_last_heartbeat)
      return;
   g_last_heartbeat = now;
   WriteAtomic("bridge\\heartbeat.json", "{" + KS("gmt_time", TS(TimeGMT())) + ","
               + KB("connected", (bool)TerminalInfoInteger(TERMINAL_CONNECTED)) + ","
               + KS("bridge", "read-only") + "}");
  }

int OnInit()
  {
   FolderCreate("bridge");
   FolderCreate("bridge\\req");
   FolderCreate("bridge\\resp");
   if(!EventSetMillisecondTimer(MathMax(50, InpPollMs)))
      return INIT_FAILED;
   Print("BridgeEA (read-only) started; polling every ", InpPollMs, " ms");
   return INIT_SUCCEEDED;
  }

void OnDeinit(const int reason)
  {
   EventKillTimer();
   FileDelete("bridge\\heartbeat.json");
  }

void OnTimer()
  {
   Heartbeat();
   string names[];
   int n = 0;
   string name;
   long fh = FileFindFirst(REQ_DIR + "*.req", name);
   if(fh != INVALID_HANDLE)
     {
      do
        {
         ArrayResize(names, n + 1);
         names[n++] = name;
        }
      while(FileFindNext(fh, name) && n < 100);
      FileFindClose(fh);
     }
   for(int i = 0; i < n; i++)
      Handle(names[i]);
  }
//+------------------------------------------------------------------+
