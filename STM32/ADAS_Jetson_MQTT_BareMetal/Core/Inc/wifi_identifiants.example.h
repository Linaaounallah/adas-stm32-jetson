/* Copy this file to wifi_identifiants.h and fill in your own values.
   wifi_identifiants.h is ignored by Git so that credentials are never published. */
#ifndef WIFI_IDENTIFIANTS_H
#define WIFI_IDENTIFIANTS_H
#define WIFI_SSID      "your-ssid"
#define WIFI_MDP       "your-wifi-password"
#define MQTT_BROKER    "192.168.1.10"   /* IPv4 of the PC running the MQTT broker */
#define MQTT_PORT      1883u
#define MQTT_CLIENT_ID "adas-stm32"
#define MQTT_TOPIC     "adas/etat"
#endif
