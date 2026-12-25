/* STM32F407: Jetson USART2 -> ESP-AT USART3 -> MQTT. No RTOS. */
#include "stm32f4xx.h"
#include "wifi_identifiants.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define GREEN (1u<<12)
#define ORANGE (1u<<13)
#define RED (1u<<14)
#define BLUE (1u<<15)
static uint32_t ms, last_jetson;
static int seen, confidence;
static char sign[8]="NONE", jetline[48];
static unsigned jn, jbad;
static char rx[512]; static unsigned head,tail;
static char wifi_line[32]; static unsigned wifi_n, wifi_bad;
volatile unsigned jetson_frames, uart_errors, mqtt_sent, stage;
static uint32_t now(void) { if(SysTick->CTRL & SysTick_CTRL_COUNTFLAG_Msk) ++ms; return ms; }
static int elapsed(uint32_t t,uint32_t d){return (uint32_t)(now()-t)>=d;}
static void led(unsigned bit,int on){GPIOD->BSRR=on?bit:bit<<16;}
static void parse_jetson(void){
    char *p=jetline+5,*q; unsigned v=0,c=0,n=0; char label[8];
    if(strncmp(jetline,"SIGN,",5)) return;
    q=strchr(p,','); if(!q || q-p>=8 || q==p) return;
    memcpy(label,p,(unsigned)(q-p));label[q-p]=0;
    if(strcmp(label,"STOP") && strcmp(label,"NONE")){
        for(p=label;*p;p++){if(*p<'0'||*p>'9'||++n>3)return;v=v*10u+(unsigned)(*p-'0');}
        if(!v||v>250)return;
    }
    p=q+1;n=0;while(*p>='0'&&*p<='9'){if(++n>3)return;c=c*10u+(unsigned)(*p++-'0');}
    if(*p||!n||c>100)return;
    strcpy(sign,label);confidence=strcmp(label,"NONE")?(int)c:0;
    last_jetson=now();seen=1;++jetson_frames;
}
static int read_uart(USART_TypeDef *u,char *c){
    uint32_t s=u->SR; if(!(s&(USART_SR_RXNE|USART_SR_ORE|USART_SR_FE|USART_SR_NE|USART_SR_PE)))return 0;
    char d=(char)u->DR; if(s&(USART_SR_ORE|USART_SR_FE|USART_SR_NE|USART_SR_PE)){++uart_errors;return -1;}
    if(!(s&USART_SR_RXNE))return 0;*c=d;return 1;
}
/* Track asynchronous Wi-Fi disconnection even outside command waits. */
static void wifi_event(char c){
    if(c=='\r')return;
    if(c=='\n'){
        if(!wifi_bad){wifi_line[wifi_n]=0;
            if(!strcmp(wifi_line,"WIFI DISCONNECT")){led(BLUE,0);led(ORANGE,0);}
        }
        wifi_n=wifi_bad=0;
    }else if(wifi_n<sizeof(wifi_line)-1)wifi_line[wifi_n++]=c;
    else wifi_bad=1;
}
/* Called during every wait and transmit, so Jetson stays serviced even during Wi-Fi join. */
static void service(void){
    char c;int r;now();
    r=read_uart(USART2,&c);if(r<0)jbad=1;
    if(r>0){if(c=='\n'){if(!jbad){jetline[jn]=0;parse_jetson();}jn=jbad=0;}
    else if(c!='\r'){if(jn<sizeof(jetline)-1)jetline[jn++]=c;else jbad=1;}}
    r=read_uart(USART3,&c);if(r>0){wifi_event(c);unsigned next=(head+1u)%sizeof(rx);if(next!=tail){rx[head]=c;head=next;}else ++uart_errors;}
    led(GREEN,seen&&!elapsed(last_jetson,1000));
}
static void delay_ms(uint32_t d){uint32_t t=now();while(!elapsed(t,d))service();}
static void init(void){
    SystemCoreClockUpdate();SysTick->LOAD=SystemCoreClock/1000u-1u;SysTick->VAL=0;SysTick->CTRL=SysTick_CTRL_CLKSOURCE_Msk|SysTick_CTRL_ENABLE_Msk;
    RCC->AHB1ENR|=RCC_AHB1ENR_GPIOAEN|RCC_AHB1ENR_GPIOCEN|RCC_AHB1ENR_GPIODEN;
    RCC->APB1ENR|=RCC_APB1ENR_USART2EN|RCC_APB1ENR_USART3EN;(void)RCC->APB1ENR;
    GPIOD->MODER=(GPIOD->MODER&~(0xFFu<<24))|(0x55u<<24);GPIOD->OTYPER&=~(GREEN|ORANGE|RED|BLUE);
    GPIOA->MODER=(GPIOA->MODER&~(15u<<4))|(10u<<4);GPIOA->AFR[0]=(GPIOA->AFR[0]&~(255u<<8))|(0x77u<<8);
    GPIOA->OTYPER&=~(3u<<2);GPIOA->OSPEEDR|=15u<<4;GPIOA->PUPDR=(GPIOA->PUPDR&~(15u<<4))|(1u<<6);
    GPIOC->MODER=(GPIOC->MODER&~(15u<<20))|(10u<<20);GPIOC->AFR[1]=(GPIOC->AFR[1]&~(255u<<8))|(0x77u<<8);
    GPIOC->OTYPER&=~(3u<<10);GPIOC->OSPEEDR|=15u<<20;GPIOC->PUPDR=(GPIOC->PUPDR&~(15u<<20))|(1u<<22);
    uint32_t ppre=(RCC->CFGR>>10)&7u,pclk=SystemCoreClock>>(ppre<4?0:ppre-3);
    RCC->APB1RSTR|=RCC_APB1RSTR_USART2RST|RCC_APB1RSTR_USART3RST;RCC->APB1RSTR&=~(RCC_APB1RSTR_USART2RST|RCC_APB1RSTR_USART3RST);
    USART2->BRR=USART3->BRR=(pclk+57600u)/115200u;
    USART2->CR1=USART3->CR1=USART_CR1_UE|USART_CR1_TE|USART_CR1_RE;
}
static int send(const char *s){while(*s){uint32_t t=now();while(!(USART3->SR&USART_SR_TXE)){service();if(elapsed(t,100))return 0;}USART3->DR=(uint8_t)*s++;service();}return 1;}
static int wait_reply(const char *want,uint32_t timeout){
    char line[192];unsigned n=0,bad=0;uint32_t t=now();
    while(!elapsed(t,timeout)){service();if(tail==head)continue;char c=rx[tail];tail=(tail+1u)%sizeof(rx);
        if(c=='>'&&!strcmp(want,">"))return 1;
        if(c=='\r')continue;
        if(c=='\n'){if(!bad){line[n]=0;if(!strcmp(line,want))return 1;if(!strcmp(line,"ERROR")||!strcmp(line,"FAIL")||!strcmp(line,"+MQTTPUB:FAIL"))return 0;}n=bad=0;}
        else if(n<sizeof(line)-1)line[n++]=c;else bad=1;
    }return 0;
}
static int command(const char *s,const char *want,uint32_t timeout){delay_ms(30);tail=head;return send(s)&&wait_reply(want,timeout);}
/* Escape ESP-AT quoted parameters, not JSON. */
static int escape_at(char *out,unsigned cap,const char *s){unsigned n=0;while(*s){char c=*s++;if(c=='\r'||c=='\n')return 0;if(c=='\\'||c=='"'||c==','){if(n+1>=cap)return 0;out[n++]='\\';}if(n+1>=cap)return 0;out[n++]=c;}out[n]=0;return 1;}
static int connect_all(void){
    char cmd[384],ssid[70],pwd[130];int n;
    led(BLUE,0);stage=1;if(!command("AT\r\n","OK",1500))return 0;
    if(!command("ATE0\r\n","OK",1500)||!command("AT+CWMODE=1\r\n","OK",3000))return 0;
    stage=2;if(!escape_at(ssid,sizeof(ssid),WIFI_SSID)||!escape_at(pwd,sizeof(pwd),WIFI_MDP))return 0;
    n=snprintf(cmd,sizeof(cmd),"AT+CWJAP=\"%s\",\"%s\"\r\n",ssid,pwd);
    if(n<0||n>=sizeof(cmd)||!command(cmd,"OK",30000))return 0;
    led(BLUE,1);stage=3;(void)command("AT+MQTTCLEAN=0\r\n","OK",2000);delay_ms(500);
    n=snprintf(cmd,sizeof(cmd),"AT+MQTTUSERCFG=0,1,\"%s\",\"\",\"\",0,0,\"\"\r\n",MQTT_CLIENT_ID);
    if(n<0||n>=sizeof(cmd)||!command(cmd,"OK",3000))return 0;
    n=snprintf(cmd,sizeof(cmd),"AT+MQTTCONN=0,\"%s\",%u,0\r\n",MQTT_BROKER,MQTT_PORT);
    return n>0&&n<sizeof(cmd)&&command(cmd,"OK",30000);
}
static int publish(void){
    char json[180],cmd[100];int online=seen&&!elapsed(last_jetson,1000);
    int n=snprintf(json,sizeof(json),"{\"panneau\":\"%s\",\"confiance\":%d,\"jetson\":%d,\"esp32\":1}",online?sign:"NONE",online?confidence:0,online);
    if(n<0||n>=sizeof(json))return 0;
    int k=snprintf(cmd,sizeof(cmd),"AT+MQTTPUBRAW=0,\"%s\",%u,0,0\r\n",MQTT_TOPIC,(unsigned)n);
    if(k<0||k>=sizeof(cmd)||!command(cmd,">",3000))return 0;
    if(!send(json)||!wait_reply("+MQTTPUB:OK",5000))return 0;
    ++mqtt_sent;return 1;
}
int main(void){
    init();led(ORANGE,1);led(RED,1);led(BLUE,1);delay_ms(1000);led(ORANGE,0);led(RED,0);led(BLUE,0);delay_ms(5000);
    for(;;){if(connect_all()){stage=4;led(RED,0);while(publish()){led(ORANGE,1);delay_ms(500);}}
        led(ORANGE,0);unsigned count=stage;for(unsigned i=0;i<count;i++){led(RED,1);delay_ms(250);led(RED,0);delay_ms(250);}delay_ms(2000);
    }
}
