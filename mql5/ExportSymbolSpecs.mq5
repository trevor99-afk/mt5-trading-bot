//+------------------------------------------------------------------+
//| ExportSymbolSpecs.mq5                                            |
//| Writes the broker's real symbol specifications and trading hours |
//| to MQL5\Files\symbol_specs.json, for the Python trading bot      |
//| (python -m bot.mt5_specs import <file>).                          |
//|                                                                  |
//| Read-only: it places no orders and does not export the account   |
//| number, name or password.                                        |
//+------------------------------------------------------------------+
#property copyright "trading-bot"
#property version   "1.00"
#property script_show_inputs
#property strict

input string InpSymbols = "XAUUSDm,EURUSDm";   // symbols to export (comma separated)
input string InpFile    = "symbol_specs.json"; // output file in MQL5\Files

string Esc(string s)
  {
   StringReplace(s, "\\", "\\\\");
   StringReplace(s, "\"", "\\\"");
   string out = "";
   for(int i = 0; i < StringLen(s); i++)          // drop control characters
     {
      ushort c = StringGetCharacter(s, i);
      if(c >= 32)
         out += ShortToString(c);
     }
   return out;
  }
string Q(const string s)                 { return "\"" + Esc(s) + "\""; }
string KV(const string k, const string v) { return Q(k) + ": " + v; }
string KS(const string k, const string v) { return KV(k, Q(v)); }
string KD(const string k, const double v) { return KV(k, DoubleToString(v, 10)); }
string KI(const string k, const long v)   { return KV(k, IntegerToString(v)); }

string HHMM(const datetime t)
  {
   int s = (int)t;
   return StringFormat("%02d:%02d", s / 3600, (s % 3600) / 60);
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
         if(i > 0)
            list += ", ";
         list += "[" + Q(HHMM(from)) + ", " + Q(HHMM(to)) + "]";
        }
      list += "]";
      out += (d > 0 ? ", " : "") + KV(days[d], list);
     }
   return out + "}";
  }

string SymbolJson(const string sym)
  {
   if(!SymbolSelect(sym, true))
      return KV(Q(sym), "{" + KS("error", "symbol not found") + "}");
   MqlTick tick;
   bool have_tick = SymbolInfoTick(sym, tick);
   double margin_buy = 0.0;
   bool have_margin = have_tick && OrderCalcMargin(ORDER_TYPE_BUY, sym, 1.0, tick.ask, margin_buy);
   ENUM_SYMBOL_CALC_MODE calc = (ENUM_SYMBOL_CALC_MODE)SymbolInfoInteger(sym, SYMBOL_TRADE_CALC_MODE);
   string f[];
   int n = 0;
   ArrayResize(f, 40);
   f[n++] = KS("description", SymbolInfoString(sym, SYMBOL_DESCRIPTION));
   f[n++] = KD("contract_size", SymbolInfoDouble(sym, SYMBOL_TRADE_CONTRACT_SIZE));
   f[n++] = KI("digits", SymbolInfoInteger(sym, SYMBOL_DIGITS));
   f[n++] = KD("point", SymbolInfoDouble(sym, SYMBOL_POINT));
   f[n++] = KD("tick_size", SymbolInfoDouble(sym, SYMBOL_TRADE_TICK_SIZE));
   f[n++] = KD("tick_value", SymbolInfoDouble(sym, SYMBOL_TRADE_TICK_VALUE));
   f[n++] = KD("tick_value_profit", SymbolInfoDouble(sym, SYMBOL_TRADE_TICK_VALUE_PROFIT));
   f[n++] = KD("tick_value_loss", SymbolInfoDouble(sym, SYMBOL_TRADE_TICK_VALUE_LOSS));
   f[n++] = KD("volume_min", SymbolInfoDouble(sym, SYMBOL_VOLUME_MIN));
   f[n++] = KD("volume_step", SymbolInfoDouble(sym, SYMBOL_VOLUME_STEP));
   f[n++] = KD("volume_max", SymbolInfoDouble(sym, SYMBOL_VOLUME_MAX));
   f[n++] = KD("volume_limit", SymbolInfoDouble(sym, SYMBOL_VOLUME_LIMIT));
   f[n++] = KI("stops_level_points", SymbolInfoInteger(sym, SYMBOL_TRADE_STOPS_LEVEL));
   f[n++] = KI("freeze_level_points", SymbolInfoInteger(sym, SYMBOL_TRADE_FREEZE_LEVEL));
   f[n++] = KS("currency_base", SymbolInfoString(sym, SYMBOL_CURRENCY_BASE));
   f[n++] = KS("profit_currency", SymbolInfoString(sym, SYMBOL_CURRENCY_PROFIT));
   f[n++] = KS("margin_currency", SymbolInfoString(sym, SYMBOL_CURRENCY_MARGIN));
   f[n++] = KS("calc_mode", EnumToString(calc));
   f[n++] = KS("trade_mode", EnumToString((ENUM_SYMBOL_TRADE_MODE)SymbolInfoInteger(sym, SYMBOL_TRADE_MODE)));
   f[n++] = KS("execution_mode", EnumToString((ENUM_SYMBOL_TRADE_EXECUTION)SymbolInfoInteger(sym, SYMBOL_TRADE_EXEMODE)));
   f[n++] = KI("filling_mode_flags", SymbolInfoInteger(sym, SYMBOL_FILLING_MODE));
   f[n++] = KI("order_mode_flags", SymbolInfoInteger(sym, SYMBOL_ORDER_MODE));
   f[n++] = KS("swap_mode", EnumToString((ENUM_SYMBOL_SWAP_MODE)SymbolInfoInteger(sym, SYMBOL_SWAP_MODE)));
   f[n++] = KD("swap_long", SymbolInfoDouble(sym, SYMBOL_SWAP_LONG));
   f[n++] = KD("swap_short", SymbolInfoDouble(sym, SYMBOL_SWAP_SHORT));
   f[n++] = KI("swap_rollover3days", SymbolInfoInteger(sym, SYMBOL_SWAP_ROLLOVER3DAYS));
   f[n++] = KD("margin_initial", SymbolInfoDouble(sym, SYMBOL_MARGIN_INITIAL));
   f[n++] = KD("margin_hedged", SymbolInfoDouble(sym, SYMBOL_MARGIN_HEDGED));
   f[n++] = KD("margin_for_1_lot_buy", have_margin ? margin_buy : -1.0);
   f[n++] = KI("spread_now_points", SymbolInfoInteger(sym, SYMBOL_SPREAD));
   f[n++] = KV("spread_float", SymbolInfoInteger(sym, SYMBOL_SPREAD_FLOAT) ? "true" : "false");
   f[n++] = KD("bid_now", have_tick ? tick.bid : 0.0);
   f[n++] = KD("ask_now", have_tick ? tick.ask : 0.0);
   f[n++] = KS("tick_time_server", have_tick ? TimeToString(tick.time, TIME_DATE | TIME_SECONDS) : "");
   f[n++] = KV("trade_sessions_server_time", Sessions(sym));
   string body = "";
   for(int i = 0; i < n; i++)
      body += (i > 0 ? ",\n    " : "\n    ") + f[i];
   return Q(sym) + ": {" + body + "\n  }";
  }

void OnStart()
  {
   string syms[];
   int count = StringSplit(InpSymbols, ',', syms);
   datetime server = TimeTradeServer(), gmt = TimeGMT();
   int offset_min = (int)MathRound((double)(server - gmt) / 1800.0) * 30;   // to the nearest 30 min
   string acct = "{"
                 + KS("server", AccountInfoString(ACCOUNT_SERVER)) + ", "
                 + KS("company", AccountInfoString(ACCOUNT_COMPANY)) + ", "
                 + KS("currency", AccountInfoString(ACCOUNT_CURRENCY)) + ", "
                 + KI("leverage", AccountInfoInteger(ACCOUNT_LEVERAGE)) + ", "
                 + KS("trade_mode", EnumToString((ENUM_ACCOUNT_TRADE_MODE)AccountInfoInteger(ACCOUNT_TRADE_MODE))) + ", "
                 + KS("margin_mode", EnumToString((ENUM_ACCOUNT_MARGIN_MODE)AccountInfoInteger(ACCOUNT_MARGIN_MODE))) + ", "
                 + KD("margin_call_level", AccountInfoDouble(ACCOUNT_MARGIN_SO_CALL)) + ", "
                 + KD("stop_out_level", AccountInfoDouble(ACCOUNT_MARGIN_SO_SO)) + ", "
                 + KD("balance", AccountInfoDouble(ACCOUNT_BALANCE)) + "}";
   string json = "{\n  " + KS("exported_at_gmt", TimeToString(gmt, TIME_DATE | TIME_SECONDS)) + ",\n  "
                 + KI("server_gmt_offset_minutes", offset_min) + ",\n  "
                 + KI("terminal_build", TerminalInfoInteger(TERMINAL_BUILD)) + ",\n  "
                 + KV("account", acct) + ",\n  "
                 + Q("symbols") + ": {\n  ";
   for(int i = 0; i < count; i++)
     {
      string s = syms[i];
      StringTrimLeft(s);
      StringTrimRight(s);
      json += (i > 0 ? ",\n  " : "") + SymbolJson(s);
     }
   json += "\n  }\n}\n";
   int h = FileOpen(InpFile, FILE_WRITE | FILE_TXT | FILE_ANSI);
   if(h == INVALID_HANDLE)
     {
      Print("ExportSymbolSpecs: cannot open ", InpFile, " error ", GetLastError());
      return;
     }
   FileWriteString(h, json);
   FileClose(h);
   Print("ExportSymbolSpecs: wrote ", TerminalInfoString(TERMINAL_DATA_PATH), "\\MQL5\\Files\\", InpFile);
  }
//+------------------------------------------------------------------+
