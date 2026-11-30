//+------------------------------------------------------------------+
//| OpenBridgeChart.mq5                                               |
//| Opens an XAUUSDm M5 chart and applies the template tbot_bridge,   |
//| which attaches BridgeEA (read-only). Skips if a BridgeEA          |
//| heartbeat is already fresh. Run from MT5's startup config.        |
//| No orders.                                                        |
//+------------------------------------------------------------------+
#property copyright "trading-bot"
#property version   "1.00"
#property strict

void OnStart()
  {
   string hb = "bridge\\heartbeat.json";
   if(FileIsExist(hb))
     {
      datetime modified = (datetime)FileGetInteger(hb, FILE_MODIFY_DATE);
      if(TimeLocal() - modified < 10)
        {
         Print("OpenBridgeChart: BridgeEA already running, nothing to do");
         return;
        }
     }
   long id = ChartOpen("XAUUSDm", PERIOD_M5);
   if(id == 0)
     {
      Print("OpenBridgeChart: ChartOpen failed, error ", GetLastError());
      return;
     }
   if(!ChartApplyTemplate(id, "tbot_bridge.tpl"))
      Print("OpenBridgeChart: ChartApplyTemplate failed, error ", GetLastError());
   else
      Print("OpenBridgeChart: XAUUSDm chart opened, BridgeEA template applied");
  }
