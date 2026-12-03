// Fictional examples for checking the interface and the sequence of views.
export const demo = {
  version: "B1-demo",
  expertId: "demo",
  demo: true,
  cards: [
    {
      id: "demo-01",
      options: [
        { code: "A", label: "Существительное, именительный падеж, единственное число" },
        { code: "B", label: "Глагол, настоящее время, 3-е лицо, единственное число" },
      ],
      views: {
        K1: { context: "… kõrvas [lumi] pehme …" },
        K2: { context: "… järven kõrvas [lumi] pehme oli …" },
        K3: { context: "… talvel järven kõrvas [lumi] pehme oli kaikil …" },
        FULL: { context: "Tänä talvel järven kõrvas [lumi] pehme oli kaikil poluil." },
      },
    },
    {
      id: "demo-02",
      options: [
        { code: "A", label: "Существительное, именительный падеж, множественное число" },
        { code: "B", label: "Существительное, винительный падеж, множественное число" },
        { code: "C", label: "Существительное, частичный падеж, единственное число" },
      ],
      views: {
        K1: { context: "… nägin [puud] tänä." },
        K2: { context: "Minä nägin [puud] tänä." },
        K3: { repeatOf: "K2" },
        FULL: { repeatOf: "K2" },
      },
    },
    {
      id: "demo-03",
      options: [
        { code: "A", label: "Глагол, I инфинитив" },
        { code: "B", label: "Глагол, настоящее время, пассив" },
      ],
      views: {
        K1: { context: "… ozab [lugeda] vanhad …" },
        K2: { context: "… hän ozab [lugeda] vanhad kirjad." },
        K3: { context: "Ken hän ozab [lugeda] vanhad kirjad?" },
        FULL: { repeatOf: "K3" },
      },
    },
  ],
};
