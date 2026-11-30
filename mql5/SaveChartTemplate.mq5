//+------------------------------------------------------------------+
//| SaveChartTemplate.mq5                                             |
//| Saves the chart it runs on (including any attached EA) as the     |
//| template "tbot_probe", so the bot can learn MT5's exact template  |
//| / chart-file format for attaching EAs without clicking.           |
//| Read-only: no orders.                                             |
//+------------------------------------------------------------------+
#property copyright "trading-bot"
#property version   "1.00"
#property strict

void OnStart()
  {
   bool ok = ChartSaveTemplate(0, "tbot_probe");
   Print("SaveChartTemplate: tbot_probe ", ok ? "saved" : "FAILED, error " + IntegerToString(GetLastError()));
  }
