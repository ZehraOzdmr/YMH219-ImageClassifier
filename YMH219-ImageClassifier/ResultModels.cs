namespace YMH219_ImageClassifier;

/// <summary>Bir sınıfın adı ve olasılığı (0 ile 1 arası).</summary>
public record ClassScore(string ClassName, float Probability);

/// <summary>Tek bir görüntünün tahmin sonucu.</summary>
public record ClassificationResult(string Label, float Confidence, IReadOnlyList<ClassScore> Scores);

/// <summary>Eğitim bittikten sonraki özet rapor.</summary>
public record TrainingReport(
    int ClassCount,
    int TotalImages,
    int TrainImages,
    int TestImages,
    double Accuracy,
    double LogLoss,
    TimeSpan Duration,
    string ModelPath,
    IReadOnlyList<string> ClassNames);