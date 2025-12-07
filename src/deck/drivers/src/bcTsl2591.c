// bcTsl2591.c
// Crazyflie + TSL2591 (SW I2C on IO_2 / IO_3)

#define DEBUG_MODULE "bcTsl2591"

#include <stdbool.h>
#include <stdint.h>

#include "debug.h"
#include "deck.h"
#include "system.h"
#include "log.h"
#include "FreeRTOS.h"
#include "task.h"

// -------------------- 핀/센서 정의 --------------------

#define SCL_PIN        DECK_GPIO_IO3
#define SDA_PIN        DECK_GPIO_IO2

#define TSL2591_ADDR   0x29        // 7-bit I2C address
#define TSL2591_CMD    0xA0        // Command bit (1001 0000b) :contentReference[oaicite:0]{index=0}

// Register addresses (without command bit)
#define TSL2591_REG_ENABLE   0x00
#define TSL2591_REG_CONTROL  0x01
#define TSL2591_REG_ID       0x12
#define TSL2591_REG_C0DATAL  0x14  // CH0 low byte, then C0DATAH, C1DATAL, C1DATAH :contentReference[oaicite:1]{index=1}

static float light_lux = 0.0f;

static bool isInit = false;
static TaskHandle_t tslTaskHandle = 0;

// -------------------- SW I2C 헬퍼 --------------------

// 속도 조절용 딜레이 (필요하면 50 → 100/200으로 늘려도 됨)
static void i2c_delay(void)
{
    volatile int i;
    for (i = 0; i < 80; i++);
}

// open-drain 에뮬레이션
static void SDA_LOW(void)
{
    pinMode(SDA_PIN, OUTPUT);
    digitalWrite(SDA_PIN, 0);
}

static void SDA_HIGH(void)
{
    pinMode(SDA_PIN, INPUT);   // 풀업에 맡김 → High
}

static void SCL_LOW(void)
{
    pinMode(SCL_PIN, OUTPUT);
    digitalWrite(SCL_PIN, 0);
}

static void SCL_HIGH(void)
{
    pinMode(SCL_PIN, INPUT);   // 풀업에 맡김 → High
}

static int SDA_READ(void)
{
    return digitalRead(SDA_PIN);
}

// I2C start / stop
static void i2c_sw_start(void)
{
    SDA_HIGH();
    SCL_HIGH();
    i2c_delay();
    SDA_LOW();
    i2c_delay();
    SCL_LOW();
}

static void i2c_sw_stop(void)
{
    SCL_LOW();
    SDA_LOW();
    i2c_delay();
    SCL_HIGH();
    i2c_delay();
    SDA_HIGH();
    i2c_delay();
}

// 1바이트 전송 + ACK 체크
static bool i2c_sw_write_byte(uint8_t data)
{
    for (int i = 0; i < 8; i++) {
        if (data & 0x80) {
            SDA_HIGH();
        }
        else {
            SDA_LOW();
        }
        data <<= 1;

        i2c_delay();
        SCL_HIGH();
        i2c_delay();
        SCL_LOW();
        i2c_delay();
    }

    // ACK 비트 읽기
    SDA_HIGH();  // 센서가 0으로 당길 수 있게 Input
    i2c_delay();
    SCL_HIGH();
    i2c_delay();

    bool ack = (SDA_READ() == 0);

    SCL_LOW();
    i2c_delay();

    return ack;
}

// 1바이트 수신 (send_ack = true → ACK, false → NACK 전송)
static uint8_t i2c_sw_read_byte(bool send_ack)
{
    uint8_t data = 0;

    SDA_HIGH();  // 입력 모드

    for (int i = 0; i < 8; i++) {
        data <<= 1;

        SCL_HIGH();
        i2c_delay();
        if (SDA_READ()) {
            data |= 0x01;
        }
        SCL_LOW();
        i2c_delay();
    }

    // ACK / NACK
    if (send_ack) {
        SDA_LOW();    // ACK(0)
    }
    else {
        SDA_HIGH();   // NACK(1)
    }
    i2c_delay();

    SCL_HIGH();
    i2c_delay();
    SCL_LOW();
    i2c_delay();

    SDA_HIGH();     // 버스 해제

    return data;
}

// -------------------- TSL2591 레지스터 R/W --------------------

static bool tsl2591_write_reg(uint8_t reg, uint8_t value)
{
    i2c_sw_start();

    // 1. 주소 + Write(0)
    if (!i2c_sw_write_byte((TSL2591_ADDR << 1) | 0)) {
        i2c_sw_stop();
        return false;
    }

    // 2. 커맨드(=CMD | reg) 전송
    if (!i2c_sw_write_byte(TSL2591_CMD | reg)) {
        i2c_sw_stop();
        return false;
    }

    // 3. 데이터 전송
    if (!i2c_sw_write_byte(value)) {
        i2c_sw_stop();
        return false;
    }

    i2c_sw_stop();
    return true;
}

// 위 write에서 오타였던 부분을 보완하기 위해
//static bool i2c_sw_write_reg(uint8_t cmd_reg)
//{
 //   return i2c_sw_write_byte(cmd_reg);
//}

static bool tsl2591_read_regs(uint8_t reg, uint8_t* buffer, int len)
{
    i2c_sw_start();

    // 주소 + Write(0)
    if (!i2c_sw_write_byte((TSL2591_ADDR << 1) | 0)) {
        i2c_sw_stop();
        return false;
    }

    // 커맨드(=CMD | reg) 전송
    if (!i2c_sw_write_byte(TSL2591_CMD | reg)) {
        i2c_sw_stop();
        return false;
    }

    // Repeated start
    i2c_sw_start();

    // 주소 + Read(1)
    if (!i2c_sw_write_byte((TSL2591_ADDR << 1) | 1)) {
        i2c_sw_stop();
        return false;
    }

    // 데이터 읽기
    for (int i = 0; i < len; i++) {
        bool ack = (i < (len - 1));
        buffer[i] = i2c_sw_read_byte(ack);
    }

    i2c_sw_stop();
    return true;
}

// -------------------- TSL2591 설정 / 측정 --------------------

static bool tsl2591_config(void)
{
    uint8_t id = 0;

    // ID 레지스터 읽기 (0x50 이 나와야 정상) :contentReference[oaicite:2]{index=2}
    if (!tsl2591_read_regs(TSL2591_REG_ID, &id, 1)) {
        DEBUG_PRINT("TSL2591: failed to read ID\n");
        return false;
    }

    DEBUG_PRINT("TSL2591: ID=0x%02X\n", id);

    // 원하는 값이 아니어도 계속 진행할 건지 여부는 필요에 따라 조정
    if (id != 0x50) {
        DEBUG_PRINT("TSL2591: unexpected ID (expected 0x50)\n");
    }

    // ENABLE: PON(비트0) + AEN(비트1) = 0x03 :contentReference[oaicite:3]{index=3}
    if (!tsl2591_write_reg(TSL2591_REG_ENABLE, 0x03)) {
        DEBUG_PRINT("TSL2591: failed to write ENABLE\n");
        return false;
    }

    // CONTROL: AGAIN=Medium(01), ATIME=200ms(001) → 0b01 0 001 = 0x11 :contentReference[oaicite:4]{index=4}
    if (!tsl2591_write_reg(TSL2591_REG_CONTROL, 0x11)) {
        DEBUG_PRINT("TSL2591: failed to write CONTROL\n");
        return false;
    }

    DEBUG_PRINT("TSL2591: config done\n");
    return true;
}

static void tsl2591_read_sample(void)
{
    uint8_t raw[4];

    // CH0/CH1 데이터 4바이트 읽기 (C0DATAL 부터) :contentReference[oaicite:5]{index=5}
    if (!tsl2591_read_regs(TSL2591_REG_C0DATAL, raw, 4)) {
        DEBUG_PRINT("TSL2591: data read failed\n");
        return;
    }

    uint16_t ch0 = (uint16_t)raw[1] << 8 | raw[0];
    uint16_t ch1 = (uint16_t)raw[3] << 8 | raw[2];

    // 간단 버전: CH0 raw 값을 lux 처럼 사용 (상대값만 쓰는 용도라면 충분)
    if (ch0 == 0xFFFF || ch1 == 0xFFFF) {
        // overflow or saturation
        light_lux = -1.0f;
    }
    else {
        light_lux = (float)ch0;
    }
}

// -------------------- FreeRTOS Task --------------------

static void tsl2591Task(void* param)
{
    systemWaitStart();   // 시스템 부팅 완료까지 대기

    while (1) {
        tsl2591_read_sample();
        vTaskDelay(M2T(100));   // 10Hz(100ms)로 측정
    }
}

// -------------------- Deck Driver --------------------

static void bcTsl2591Init(DeckInfo* info)
{
    if (isInit) {
        return;
    }

    // 기본 상태: 둘 다 High (Input)
    pinMode(SCL_PIN, INPUT);
    pinMode(SDA_PIN, INPUT);

    DEBUG_PRINT("bcTsl2591: init (SW I2C on IO2/IO3)\n");

    if (!tsl2591_config()) {
        DEBUG_PRINT("bcTsl2591: config failed\n");
    }

    // 측정 Task 생성
    xTaskCreate(tsl2591Task, "tsl2591",
        2 * configMINIMAL_STACK_SIZE,
        NULL, 2, &tslTaskHandle);

    isInit = true;
}

static bool bcTsl2591Test(void)
{
    // 간단히 ID 한 번 더 읽어봐도 되고, 그냥 isInit만 확인해도 됨
    return isInit;
}

static const DeckDriver bcTsl2591Driver = {
  .name = "bcTsl2591",
  .vid = 0,
  .pid = 0,

  //.usedGpio = DECK_USING_IO_2 | DECK_USING_IO_3,
  .usedGpio = 0,
  .init = bcTsl2591Init,
  .test = bcTsl2591Test,
};

DECK_DRIVER(bcTsl2591Driver);

// -------------------- LOG 그룹 --------------------

LOG_GROUP_START(tsl2591)
LOG_ADD(LOG_FLOAT, lux, &light_lux)
LOG_GROUP_STOP(tsl2591)
