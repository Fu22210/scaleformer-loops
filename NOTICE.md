# Происхождение кода и данных

Проект Тимофея Карягина исследует уточнение прогноза и общие веса в Scaleformer. Исходная реализация и её адаптация сопровождаются [текстом CC BY-NC-SA 4.0](LICENSE). У сторонних компонентов сохранены их собственные уведомления и лицензии.

- Mohammad Amin Shabani, Amir Abdi, Lili Meng, Tristan Sylvain. [Scaleformer: Iterative Multi-scale Refining Transformers for Time Series Forecasting](https://arxiv.org/abs/2206.04038), ICLR 2023. В [evidence/paper.csv](evidence/paper.csv) собраны опубликованные значения из таблиц 1, 5 и 7 версии v4.
- Код основан на [BorealisAI/scaleformer](https://github.com/BorealisAI/scaleformer/tree/a83e47ba9a5c54f73c86eed807494d3f52a799b5). Copyright Royal Bank of Canada и THUML, Tsinghua University. Список адаптаций есть в [vendor/scaleformer](vendor/scaleformer/README.md).
- В исходном проекте использованы компоненты [Autoformer](https://github.com/thuml/Autoformer) и [FEDformer](https://github.com/MAZiqing/FEDformer). Уведомления авторов оставлены в файлах.
- Адаптивная функция потерь взята из [robust_loss_pytorch](https://github.com/jonbarron/robust_loss_pytorch) Джонатана Баррона, Copyright 2019 The Google Research Authors. Сохранён [текст Apache 2.0](vendor/scaleformer/robust-loss-LICENSE).
- Ряды ILI и Exchange доступны в [Time-Series-Library](https://huggingface.co/datasets/thuml/Time-Series-Library), ETTh1 в [ETDataset](https://github.com/zhouhaoyi/ETDataset). Загрузчик проверяет SHA‑256 каждого файла. Исходные датасеты в репозиторий не входят. Права на них остаются у их авторов.

В [CITATION.cff](CITATION.cff) приведены сведения для цитирования. Исследовательские выводы по дополнительным экспериментам принадлежат этому проекту.
