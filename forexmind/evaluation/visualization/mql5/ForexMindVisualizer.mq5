//+------------------------------------------------------------------+
//| ForexMindVisualizer.mq5                                          |
//| Simulation-only renderer for ForexMind JSONL events.              |
//| It never sends broker orders and never calculates PnL.             |
//+------------------------------------------------------------------+
#property strict
#property version "1.0"

input string EventFile = "ForexMind\\events.jsonl";
input string ControlFile = "ForexMind\\control.txt";
input int PollMilliseconds = 250;
input color ProfitColor = clrLimeGreen;
input color LossColor = clrTomato;
input color ForcedColor = clrOrange;

long g_offset = 0;
string g_prefix = "ForexMind_";

string JsonValue(const string text, const string key)
  {
   string token = "\"" + key + "\"";
   int p = StringFind(text, token);
   if(p < 0) return "";
   p = StringFind(text, ":", p + StringLen(token));
   if(p < 0) return "";
   p++;
   while(p < StringLen(text) && (StringGetCharacter(text, p) == ' ' || StringGetCharacter(text, p) == '\t')) p++;
   if(p >= StringLen(text)) return "";
   if(StringGetCharacter(text, p) == '"')
     {
      int end = StringFind(text, "\"", p + 1);
      return end < 0 ? "" : StringSubstr(text, p + 1, end - p - 1);
     }
   int end = p;
   while(end < StringLen(text))
     {
      ushort c = StringGetCharacter(text, end);
      if(c == ',' || c == '}' || c == ']') break;
      end++;
     }
   string raw = StringSubstr(text, p, end - p);
   StringTrimLeft(raw);
   StringTrimRight(raw);
   return raw;
  }

datetime EventTime(const string value)
  {
   string t = value;
   StringReplace(t, "T", " ");
   StringReplace(t, "-", ".");
   int dot = StringFind(t, ".", 11);
   if(dot > 0) t = StringSubstr(t, 0, dot);
   return StringToTime(t);
  }

double EventNumber(const string text, const string key)
  {
   string value = JsonValue(text, key);
   if(value == "" || value == "null") return 0.0;
   return StringToDouble(value);
  }

void WriteCommand(const string command)
  {
   int handle = FileOpen(ControlFile, FILE_WRITE | FILE_TXT | FILE_ANSI | FILE_COMMON);
   if(handle == INVALID_HANDLE) return;
   FileWriteString(handle, command + "\n");
   FileClose(handle);
  }

void MakeButton(const string name, const string text, const int x, const int y)
  {
   if(ObjectFind(0, name) >= 0) ObjectDelete(0, name);
   ObjectCreate(0, name, OBJ_BUTTON, 0, 0, 0);
   ObjectSetInteger(0, name, OBJPROP_CORNER, CORNER_LEFT_UPPER);
   ObjectSetInteger(0, name, OBJPROP_XDISTANCE, x);
   ObjectSetInteger(0, name, OBJPROP_YDISTANCE, y);
   ObjectSetInteger(0, name, OBJPROP_XSIZE, 70);
   ObjectSetInteger(0, name, OBJPROP_YSIZE, 22);
   ObjectSetString(0, name, OBJPROP_TEXT, text);
  }

void ClearForexMindObjects()
  {
   int total = ObjectsTotal(0, 0, -1);
   for(int i = total - 1; i >= 0; i--)
     {
      string name = ObjectName(0, i, 0, -1);
      if(StringFind(name, g_prefix) == 0) ObjectDelete(0, name);
     }
  }

void DrawTrade(const string line)
  {
   datetime when = EventTime(JsonValue(line, "timestamp"));
   double price = EventNumber(line, "execution_price");
   if(price <= 0.0) return;
   string sequence = JsonValue(line, "sequence");
   string trade_type = JsonValue(line, "trade_type");
   string direction = JsonValue(line, "direction");
   double pnl = EventNumber(line, "realized_pnl");
   string name = g_prefix + "trade_" + sequence;
   ObjectCreate(0, name, OBJ_ARROW, 0, when, price);
   ObjectSetInteger(0, name, OBJPROP_ARROWCODE, direction == "buy" ? 233 : 234);
   ObjectSetInteger(0, name, OBJPROP_COLOR, trade_type == "forced_liquidation" ? ForcedColor : (pnl >= 0.0 ? ProfitColor : LossColor));
   ObjectSetInteger(0, name, OBJPROP_WIDTH, 2);

   string line_name = name + "_price";
   ObjectCreate(0, line_name, OBJ_HLINE, 0, 0, price);
   ObjectSetInteger(0, line_name, OBJPROP_COLOR, pnl >= 0.0 ? ProfitColor : LossColor);
   ObjectSetInteger(0, line_name, OBJPROP_STYLE, STYLE_DOT);
   ObjectSetString(0, line_name, OBJPROP_TOOLTIP, trade_type + " PnL=" + DoubleToString(pnl, 2));
  }

void ProcessEvent(const string line)
  {
   string event_type = JsonValue(line, "event_type");
   if(event_type == "trade")
      DrawTrade(line);
   else if(event_type == "account")
     {
      double equity = EventNumber(line, "equity");
      double balance = EventNumber(line, "balance");
      double pnl = EventNumber(line, "realized_pnl") + EventNumber(line, "unrealized_pnl");
      Comment("ForexMind simulation\nBalance: ", DoubleToString(balance, 2),
              "\nEquity: ", DoubleToString(equity, 2),
              "\nPnL: ", DoubleToString(pnl, 2),
              "\nPosition: ", JsonValue(line, "position"),
              "\nUnits: ", DoubleToString(EventNumber(line, "position_units"), 2));
     }
  }

void ReadNewEvents()
  {
   int handle = FileOpen(EventFile, FILE_READ | FILE_TXT | FILE_ANSI | FILE_COMMON | FILE_SHARE_READ | FILE_SHARE_WRITE);
   if(handle == INVALID_HANDLE) return;
   FileSeek(handle, g_offset, SEEK_SET);
   while(!FileIsEnding(handle))
     {
      string line = FileReadString(handle);
      g_offset = FileTell(handle);
      if(StringLen(line) > 0) ProcessEvent(line);
     }
   FileClose(handle);
  }

int OnInit()
  {
   EventSetMillisecondTimer(MathMax(50, PollMilliseconds));
   MakeButton(g_prefix + "start", "Start", 10, 20);
   MakeButton(g_prefix + "pause", "Pause", 85, 20);
   MakeButton(g_prefix + "step", "Step", 160, 20);
   MakeButton(g_prefix + "stop", "Stop", 235, 20);
   MakeButton(g_prefix + "clear", "Clear", 310, 20);
   Comment("ForexMindVisualizer: waiting for JSONL simulation events");
   return INIT_SUCCEEDED;
  }

void OnDeinit(const int reason)
  {
   EventKillTimer();
   Comment("");
  }

void OnTimer()
  {
   ReadNewEvents();
  }

void OnChartEvent(const int id, const long &lparam, const double &dparam, const string &sparam)
  {
   if(id != CHARTEVENT_OBJECT_CLICK) return;
   if(sparam == g_prefix + "start") WriteCommand("start");
   else if(sparam == g_prefix + "pause") WriteCommand("pause");
   else if(sparam == g_prefix + "step") WriteCommand("step");
   else if(sparam == g_prefix + "stop") WriteCommand("stop");
   else if(sparam == g_prefix + "clear") ClearForexMindObjects();
  }
