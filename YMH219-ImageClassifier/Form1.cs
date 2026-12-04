using System.Text;

namespace YMH219_ImageClassifier;

public partial class Form1 : Form
{
    // Eğitilen model bu yola kaydedilir, uygulama açılırken buradan yüklenir.
    private static readonly string DefaultModelPath =
        Path.Combine(AppContext.BaseDirectory, "Models", "model.zip");

    private readonly ImageClassifierTrainer _trainer = new();
    private readonly ImageClassifierService _service = new();
    private bool _isBusy;

    private PictureBox pictureBox = null!;
    private Label lblPrediction = null!;
    private Label lblConfidence = null!;
    private ProgressBar pbConfidence = null!;
    private ListBox lstScores = null!;
    private TextBox txtInfo = null!;
    private Button btnTrain = null!;
    private Button btnLoad = null!;
    private Button btnSelect = null!;
    private ToolStripStatusLabel lblStatus = null!;
    private ToolStripProgressBar busyBar = null!;

    public Form1()
    {
        InitializeComponent();
        BuildUi();
    }

    // ---------------- Arayüz ----------------

    private void BuildUi()
    {
        Text = "ML.NET Görüntü Sınıflandırıcı";
        StartPosition = FormStartPosition.CenterScreen;
        ClientSize = new Size(1150, 720);
        MinimumSize = new Size(950, 620);

        var root = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            ColumnCount = 2,
            RowCount = 2,
            Padding = new Padding(8)
        };
        root.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 58F));
        root.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 42F));
        root.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        root.RowStyles.Add(new RowStyle(SizeType.Percent, 100F));

        // Üst düğme çubuğu
        var toolbar = new FlowLayoutPanel
        {
            Dock = DockStyle.Fill,
            AutoSize = true,
            WrapContents = true
        };
        btnTrain = CreateButton("Model Eğit...", BtnTrain_Click);
        btnLoad = CreateButton("Modeli Yükle...", BtnLoad_Click);
        btnSelect = CreateButton("Görüntü Seç...", BtnSelect_Click);
        toolbar.Controls.AddRange(new Control[] { btnTrain, btnLoad, btnSelect });
        root.Controls.Add(toolbar, 0, 0);
        root.SetColumnSpan(toolbar, 2);

        // Sol: görüntü
        pictureBox = new PictureBox
        {
            Dock = DockStyle.Fill,
            SizeMode = PictureBoxSizeMode.Zoom,
            BorderStyle = BorderStyle.FixedSingle,
            BackColor = Color.WhiteSmoke,
            Margin = new Padding(4)
        };
        root.Controls.Add(pictureBox, 0, 1);

        // Sağ: sonuçlar
        var right = new TableLayoutPanel
        {
            Dock = DockStyle.Fill,
            ColumnCount = 1,
            RowCount = 7,
            Margin = new Padding(12, 4, 4, 4)
        };
        right.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100F));
        for (int i = 0; i < 4; i++)
            right.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        right.RowStyles.Add(new RowStyle(SizeType.Percent, 40F));
        right.RowStyles.Add(new RowStyle(SizeType.AutoSize));
        right.RowStyles.Add(new RowStyle(SizeType.Percent, 60F));

        lblPrediction = new Label
        {
            Text = "Tahmin: -",
            AutoSize = true,
            Dock = DockStyle.Fill,
            Font = new Font("Segoe UI", 20F, FontStyle.Bold),
            Margin = new Padding(3, 0, 3, 6)
        };
        lblConfidence = new Label
        {
            Text = "Güven: -",
            AutoSize = true,
            Dock = DockStyle.Fill,
            Font = new Font("Segoe UI", 13F),
            Margin = new Padding(3, 0, 3, 6)
        };
        pbConfidence = new ProgressBar
        {
            Dock = DockStyle.Fill,
            Minimum = 0,
            Maximum = 100,
            Height = 26,
            Margin = new Padding(3, 3, 3, 10)
        };
        var lblScoresTitle = new Label
        {
            Text = "Tüm sınıfların olasılıkları:",
            AutoSize = true,
            Font = new Font("Segoe UI", 10F, FontStyle.Bold),
            Margin = new Padding(3, 6, 3, 3)
        };
        lstScores = new ListBox
        {
            Dock = DockStyle.Fill,
            Font = new Font("Consolas", 12F),
            IntegralHeight = false
        };
        var lblInfoTitle = new Label
        {
            Text = "Model bilgisi:",
            AutoSize = true,
            Font = new Font("Segoe UI", 10F, FontStyle.Bold),
            Margin = new Padding(3, 10, 3, 3)
        };
        txtInfo = new TextBox
        {
            Dock = DockStyle.Fill,
            Multiline = true,
            ReadOnly = true,
            ScrollBars = ScrollBars.Vertical,
            BackColor = SystemColors.Window
        };

        right.Controls.Add(lblPrediction, 0, 0);
        right.Controls.Add(lblConfidence, 0, 1);
        right.Controls.Add(pbConfidence, 0, 2);
        right.Controls.Add(lblScoresTitle, 0, 3);
        right.Controls.Add(lstScores, 0, 4);
        right.Controls.Add(lblInfoTitle, 0, 5);
        right.Controls.Add(txtInfo, 0, 6);
        root.Controls.Add(right, 1, 1);

        // Alt durum çubuğu
        var statusStrip = new StatusStrip();
        lblStatus = new ToolStripStatusLabel("Hazır.")
        {
            Spring = true,
            TextAlign = ContentAlignment.MiddleLeft
        };
        busyBar = new ToolStripProgressBar
        {
            Style = ProgressBarStyle.Marquee,
            MarqueeAnimationSpeed = 30,
            Width = 160,
            Visible = false
        };
        statusStrip.Items.AddRange(new ToolStripItem[] { lblStatus, busyBar });

        Controls.Add(root);
        Controls.Add(statusStrip);
    }

    private static Button CreateButton(string text, EventHandler onClick)
    {
        var button = new Button
        {
            Text = text,
            AutoSize = true,
            AutoSizeMode = AutoSizeMode.GrowAndShrink,
            Padding = new Padding(14, 6, 14, 6),
            Margin = new Padding(4, 4, 12, 8)
        };
        button.Click += onClick;
        return button;
    }

    // ---------------- Açılış / kapanış ----------------

    protected override async void OnShown(EventArgs e)
    {
        base.OnShown(e);

        if (File.Exists(DefaultModelPath))
        {
            await LoadModelAsync(DefaultModelPath);
        }
        else
        {
            SetStatus("Model bulunamadı. 'Model Eğit' ile eğitin veya 'Modeli Yükle' ile seçin.");
            UpdateInfo();
        }
    }

    protected override void OnFormClosing(FormClosingEventArgs e)
    {
        if (_isBusy && e.CloseReason == CloseReason.UserClosing)
        {
            DialogResult answer = MessageBox.Show(this,
                "İşlem devam ediyor. Yine de kapatmak istiyor musunuz?",
                "Uyarı", MessageBoxButtons.YesNo, MessageBoxIcon.Question);
            if (answer != DialogResult.Yes)
            {
                e.Cancel = true;
                return;
            }
        }
        base.OnFormClosing(e);
    }

    protected override void OnFormClosed(FormClosedEventArgs e)
    {
        _service.Dispose();
        base.OnFormClosed(e);
    }

    // ---------------- Düğme olayları ----------------

    private async void BtnTrain_Click(object? sender, EventArgs e)
    {
        using var dialog = new FolderBrowserDialog
        {
            Description = "Kedi ve köpek klasörlerinin bulunduğu klasörü seçin (ör. train).",
            UseDescriptionForTitle = true
        };
        if (dialog.ShowDialog(this) != DialogResult.OK)
            return;

        string datasetFolder = dialog.SelectedPath;
        SetBusy(true, "Eğitim başlıyor...");
        var progress = new Progress<string>(message => lblStatus.Text = message);

        try
        {
            TrainingReport report = await Task.Run(
                () => _trainer.Train(datasetFolder, DefaultModelPath, 500, progress));
            await Task.Run(() => _service.LoadModel(report.ModelPath));

            UpdateInfo(report);
            SetStatus("Eğitim tamamlandı. Model yüklendi.");

            string classes = string.Join(", ", report.ClassNames);
            string duration = report.Duration.ToString(@"mm\:ss");
            MessageBox.Show(this,
                "Eğitim tamamlandı.\n\n" +
                $"Sınıflar ({report.ClassCount}): {classes}\n" +
                $"Görüntü sayısı: {report.TotalImages} (eğitim {report.TrainImages}, test {report.TestImages})\n" +
                $"Doğruluk (test): %{report.Accuracy * 100:F1}\n" +
                $"Süre: {duration}\n" +
                "Ortam: CPU\n\n" +
                $"Model kaydedildi:\n{report.ModelPath}",
                "Eğitim tamamlandı", MessageBoxButtons.OK, MessageBoxIcon.Information);
        }
        catch (Exception ex)
        {
            SetStatus("Eğitim başarısız.");
            MessageBox.Show(this, "Eğitim sırasında hata oluştu:\n\n" + ex.Message,
                "Hata", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
        finally
        {
            SetBusy(false);
        }
    }

    private async void BtnLoad_Click(object? sender, EventArgs e)
    {
        using var dialog = new OpenFileDialog
        {
            Title = "Model dosyası seçin",
            Filter = "ML.NET modeli (*.zip)|*.zip|Tüm dosyalar|*.*"
        };
        if (dialog.ShowDialog(this) != DialogResult.OK)
            return;

        await LoadModelAsync(dialog.FileName);
    }

    private async void BtnSelect_Click(object? sender, EventArgs e)
    {
        using var dialog = new OpenFileDialog
        {
            Title = "Görüntü seçin",
            Filter = "Görüntü dosyaları|*.jpg;*.jpeg;*.png;*.bmp|Tüm dosyalar|*.*"
        };
        if (dialog.ShowDialog(this) != DialogResult.OK)
            return;

        await ClassifyImageAsync(dialog.FileName);
    }

    // ---------------- İşlemler ----------------

    private async Task LoadModelAsync(string path)
    {
        SetBusy(true, "Model yükleniyor...");
        try
        {
            await Task.Run(() => _service.LoadModel(path));
            SetStatus("Model yüklendi: " + Path.GetFileName(path));
        }
        catch (Exception ex)
        {
            SetStatus("Model yüklenemedi: " + ex.Message);
            MessageBox.Show(this, ex.Message, "Model yüklenemedi",
                MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
        finally
        {
            SetBusy(false);
            UpdateInfo();
        }
    }

    private async Task ClassifyImageAsync(string path)
    {
        ClearResult();
        if (!ShowImage(path))
            return;

        if (!_service.IsModelLoaded)
        {
            SetStatus("Model yüklü değil.");
            MessageBox.Show(this,
                "Henüz model yok. Önce 'Model Eğit' ile eğitin veya 'Modeli Yükle' ile bir model seçin.",
                "Model yok", MessageBoxButtons.OK, MessageBoxIcon.Information);
            return;
        }

        SetBusy(true, "Tahmin yapılıyor...");
        try
        {
            ClassificationResult result = await Task.Run(() => _service.Predict(path));
            ShowResult(result);
            SetStatus("Tamamlandı: " + Path.GetFileName(path));
        }
        catch (Exception ex)
        {
            SetStatus("Tahmin başarısız.");
            MessageBox.Show(this, ex.Message, "Hata",
                MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
        finally
        {
            SetBusy(false);
        }
    }

    private bool ShowImage(string path)
    {
        try
        {
            if (!File.Exists(path))
                throw new FileNotFoundException("Dosya bulunamadı.");

            using FileStream stream = File.OpenRead(path);
            using Image original = Image.FromStream(stream);
            var copy = new Bitmap(original); // dosya kilitlenmesin diye kopya alınır

            pictureBox.Image?.Dispose();
            pictureBox.Image = copy;
            return true;
        }
        catch (Exception ex)
        {
            SetStatus("Görüntü açılamadı.");
            MessageBox.Show(this,
                "Seçilen dosya açılamadı veya geçerli bir resim değil.\n\n" + ex.Message,
                "Geçersiz dosya", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return false;
        }
    }

    // ---------------- Yardımcılar ----------------

    private void ShowResult(ClassificationResult result)
    {
        lblPrediction.Text = "Tahmin: " + result.Label;
        lblConfidence.Text = $"Güven: %{result.Confidence * 100:F1}";
        lblConfidence.ForeColor = result.Confidence < 0.7f ? Color.DarkOrange : Color.ForestGreen;
        pbConfidence.Value = Math.Clamp((int)Math.Round(result.Confidence * 100), 0, 100);

        lstScores.Items.Clear();
        foreach (ClassScore score in result.Scores)
            lstScores.Items.Add($"{score.ClassName,-12} %{score.Probability * 100:F2}");
    }

    private void ClearResult()
    {
        lblPrediction.Text = "Tahmin: -";
        lblConfidence.Text = "Güven: -";
        lblConfidence.ForeColor = SystemColors.ControlText;
        pbConfidence.Value = 0;
        lstScores.Items.Clear();
    }

    private void UpdateInfo(TrainingReport? report = null)
    {
        var sb = new StringBuilder();
        if (_service.IsModelLoaded)
        {
            sb.AppendLine("Model: " + _service.ModelPath);
            sb.AppendLine($"Sınıf sayısı: {_service.ClassNames.Count} ({string.Join(", ", _service.ClassNames)})");
        }
        else
        {
            sb.AppendLine("Model yüklü değil.");
        }

        if (report != null)
        {
            string duration = report.Duration.ToString(@"mm\:ss");
            sb.AppendLine();
            sb.AppendLine("Son eğitim özeti:");
            sb.AppendLine($"Görüntü: {report.TotalImages} (eğitim {report.TrainImages}, test {report.TestImages})");
            sb.AppendLine($"Doğruluk (test): %{report.Accuracy * 100:F1}");
            sb.AppendLine("Süre: " + duration);
            sb.AppendLine("Ortam: CPU");
        }

        txtInfo.Text = sb.ToString();
    }

    private void SetBusy(bool busy, string? status = null)
    {
        _isBusy = busy;
        btnTrain.Enabled = !busy;
        btnLoad.Enabled = !busy;
        btnSelect.Enabled = !busy;
        busyBar.Visible = busy;
        if (status != null)
            lblStatus.Text = status;
    }

    private void SetStatus(string text)
    {
        lblStatus.Text = text;
    }
}