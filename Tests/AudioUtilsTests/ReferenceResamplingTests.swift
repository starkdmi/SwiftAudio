//
//  ReferenceResamplingTests.swift
//  AudioUtilsTests
//
//  The torchaudio and FFmpeg resamplers against stored reference output, and the engine
//  under them against a scalar implementation.
//

import XCTest
@testable import AudioUtils

/// Pins ``resampleTorchaudio(_:fromRate:toRate:lowpassFilterWidth:rolloff:method:)`` and
/// ``resampleFFmpeg(_:fromRate:toRate:filterSize:cutoff:kaiserBeta:)``.
///
/// Three kinds of check:
///
///   - Stored output of `torchaudio.transforms.Resample` (torchaudio 2.11.0) and of
///     `ffmpeg -ar` (FFmpeg 9.0.2). The input comes from a linear congruential
///     generator, so both sides have the same samples without a file. Per case the
///     first six, middle six and last six output samples are stored, which covers both
///     ends, together with the frame count and the sum of absolute values of the whole
///     output.
///   - ``PhaseTable/apply(to:outputCount:leading:trailing:)``, which works in blocks
///     with Accelerate, against the same arithmetic written out one sample at a time.
///   - Properties that hold whatever the reference: linearity, shift invariance,
///     passband and stopband levels, behaviour at the limits of the arguments.
///
/// These run on `[Float]` and Accelerate only.
final class ReferenceResamplingTests: XCTestCase {

    // MARK: - Input

    /// 24-bit integers from a linear congruential generator, scaled to [-1, 1). Every
    /// value is exact in `Float`.
    private func noise(_ count: Int, seed: UInt32 = 12345) -> [Float] {
        var state = seed
        return (0..<count).map { _ in
            state = state &* 1_664_525 &+ 1_013_904_223
            return Float(Int32(bitPattern: state) >> 8) / 8_388_608
        }
    }

    private func tone(_ frequency: Double, rate: Int, count: Int) -> [Float] {
        (0..<count).map { Float(sin(2 * Double.pi * frequency * Double($0) / Double(rate))) }
    }

    private func rootMeanSquare(_ samples: ArraySlice<Float>) -> Double {
        (samples.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(samples.count)).squareRoot()
    }

    func testNoiseGenerator() {
        let expected: [Float] = [0.04080533981323242, 0.033095598220825195, -0.9136884212493896, -0.7301919460296631]
        XCTAssertEqual(noise(4), expected)
    }

    // MARK: - Stored reference output

    private struct Fixture {
        let from: Int
        let to: Int
        let count: Int
        let frames: Int
        let indices: [Int]
        let values: [Float]
        let absoluteSum: Double
    }

    private func check(
        _ output: [Float], against fixture: Fixture, accuracy: Float,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        let label = "\(fixture.from) -> \(fixture.to), \(fixture.count) samples"
        XCTAssertEqual(output.count, fixture.frames, label, file: file, line: line)
        guard output.count == fixture.frames else { return }
        for (index, expected) in zip(fixture.indices, fixture.values) {
            XCTAssertEqual(
                output[index], expected, accuracy: accuracy, "\(label), sample \(index)",
                file: file, line: line)
        }
        let sum = output.reduce(0.0) { $0 + Double(abs($1)) }
        XCTAssertEqual(
            sum, fixture.absoluteSum, accuracy: max(fixture.absoluteSum * 2e-6, 1e-6), label,
            file: file, line: line)
    }

    private let torchaudioFixtures: [Fixture] = [
        Fixture(from: 48000, to: 16000, count: 3000, frames: 1000,
                indices: [0, 1, 2, 3, 4, 5, 500, 501, 502, 503, 504, 505, 994, 995, 996, 997, 998, 999],
                values: [-0.14421962201595306, -0.4107496440410614, 0.06029418483376503, -0.5111769437789917, -0.15930233895778656, 0.4015663266181946, -0.30882805585861206, -0.7024697065353394, 0.4339061975479126, 0.09508103877305984, -0.3791734576225281, -0.20504535734653473, 0.42139214277267456, 0.004068166017532349, 0.0543237030506134, 0.20809708535671234, -0.2505453824996948, 0.14553238451480865],
                absoluteSum: 256.13300249735767),
        Fixture(from: 44100, to: 16000, count: 3001, frames: 1089,
                indices: [0, 1, 2, 3, 4, 5, 544, 545, 546, 547, 548, 549, 1083, 1084, 1085, 1086, 1087, 1088],
                values: [-0.07274977117776871, -0.5477953553199768, 0.19469331204891205, -0.5502901673316956, -0.19839231669902802, 0.030094865709543228, -0.1305602341890335, -0.8670108914375305, 0.14977839589118958, 0.3499007821083069, -0.17231541872024536, -0.3832786977291107, -0.03534401208162308, 0.004888486582785845, 0.30813565850257874, -0.27515995502471924, 0.07975694537162781, 0.0007415254949592054],
                absoluteSum: 294.5182093412732),
        Fixture(from: 24000, to: 16000, count: 2401, frames: 1601,
                indices: [0, 1, 2, 3, 4, 5, 800, 801, 802, 803, 804, 805, 1595, 1596, 1597, 1598, 1599, 1600],
                values: [0.13006451725959778, -0.44147634506225586, -0.8331950902938843, 0.15010029077529907, 0.5705236196517944, -0.9837849736213684, -0.7388519048690796, -0.012660757638514042, 0.058094799518585205, -0.320293128490448, -0.6843883991241455, -0.042479757219552994, 0.39028114080429077, 0.26941895484924316, -0.5131303071975708, -0.11478736251592636, -0.7908039689064026, -0.11142504215240479],
                absoluteSum: 591.3102742263436),
        Fixture(from: 22050, to: 16000, count: 2207, frames: 1602,
                indices: [0, 1, 2, 3, 4, 5, 801, 802, 803, 804, 805, 806, 1596, 1597, 1598, 1599, 1600, 1601],
                values: [0.13518428802490234, -0.37960559129714966, -0.8462965488433838, -0.20093494653701782, 0.7620840668678284, -0.4344087541103363, 0.9797430038452148, 0.8593673706054688, 0.8145650029182434, 0.5694000124931335, -0.6771101355552673, 0.31101852655410767, -0.6336380243301392, -0.24593892693519592, -0.3142798840999603, -0.2876274585723877, -0.6603057384490967, 0.1567739099264145],
                absoluteSum: 624.6088167195949),
        Fixture(from: 96000, to: 16000, count: 3005, frames: 501,
                indices: [0, 1, 2, 3, 4, 5, 250, 251, 252, 253, 254, 255, 495, 496, 497, 498, 499, 500],
                values: [-0.1202828511595726, -0.2962685823440552, -0.08471566438674927, 0.31995922327041626, 0.3098449110984802, 0.20179328322410583, -0.5222443342208862, 0.07082768529653549, -0.13941116631031036, -0.41724199056625366, -0.16340067982673645, 0.3525746762752533, 0.3714311420917511, -0.48589658737182617, 0.119914211332798, 0.08447836339473724, 0.0129789337515831, -0.24086321890354156],
                absoluteSum: 88.42772924317978),
        Fixture(from: 8000, to: 16000, count: 1500, frames: 3000,
                indices: [0, 1, 2, 3, 4, 5, 1500, 1501, 1502, 1503, 1504, 1505, 2994, 2995, 2996, 2997, 2998, 2999],
                values: [0.04452071711421013, 0.16060860455036163, 0.029352497309446335, -0.4364378750324249, -0.9120978713035583, -1.0236774682998657, 0.6484179496765137, 1.0581830739974976, 0.9058677554130554, 0.7740747332572937, 0.7499714493751526, 0.5504546761512756, -0.04195863753557205, -0.49127063155174255, -0.8800666332244873, -0.6101835370063782, -0.03884274140000343, 0.16111095249652863],
                absoluteSum: 1413.8949026660994),
        Fixture(from: 16000, to: 24000, count: 2000, frames: 3000,
                indices: [0, 1, 2, 3, 4, 5, 1500, 1501, 1502, 1503, 1504, 1505, 2994, 2995, 2996, 2997, 2998, 2999],
                values: [0.04452071711421013, 0.15756110846996307, -0.2580367624759674, -0.9120978713035583, -0.9602855443954468, -0.4543450176715851, 0.849115788936615, -0.5797635316848755, -0.2566295862197876, 0.9568430781364441, 0.2820225656032562, -0.21552947163581848, 0.371969997882843, 0.7268983721733093, 0.5625619292259216, -0.45143023133277893, -1.0050036907196045, -0.5820286273956299],
                absoluteSum: 1422.6915202909004),
        Fixture(from: 16000, to: 44100, count: 1203, frames: 3316,
                indices: [0, 1, 2, 3, 4, 5, 1658, 1659, 1660, 1661, 1662, 1663, 3310, 3311, 3312, 3313, 3314, 3315],
                values: [0.04452071711421013, 0.1404845267534256, 0.14745642244815826, -0.03351903334259987, -0.38331905007362366, -0.762377142906189, -0.2730429470539093, -0.42983323335647583, -0.43127718567848206, -0.3002076745033264, -0.11852215230464935, 0.07422707974910736, -0.4553431272506714, -0.2215331792831421, 0.047970980405807495, 0.221898153424263, 0.22410739958286285, 0.10327386111021042],
                absoluteSum: 1565.0723784764414),
        Fixture(from: 44100, to: 48000, count: 2000, frames: 2177,
                indices: [0, 1, 2, 3, 4, 5, 1088, 1089, 1090, 1091, 1092, 1093, 2171, 2172, 2173, 2174, 2175, 2176],
                values: [0.04452071711421013, 0.07673881947994232, -0.7837114334106445, -0.90910404920578, -0.2538045048713684, -0.10880400985479355, 1.1738624572753906, -0.31954020261764526, -0.025055281817913055, 0.7956905364990234, -0.24168406426906586, 0.34333160519599915, 0.01155533455312252, 0.37985897064208984, 0.5960251688957214, 0.5295823216438293, -0.8122450113296509, -0.7133350968360901],
                absoluteSum: 1034.5172629160224),
        Fixture(from: 48000, to: 16000, count: 3, frames: 1,
                indices: [0],
                values: [-0.10119811445474625],
                absoluteSum: 0.10119811445474625),
        Fixture(from: 16000, to: 24000, count: 1, frames: 2,
                indices: [0, 1],
                values: [0.0403972864151001, 0.016568506136536598],
                absoluteSum: 0.056965792551636696),
        Fixture(from: 44100, to: 16000, count: 40, frames: 15,
                indices: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
                values: [-0.07274976372718811, -0.5477953553199768, 0.19469334185123444, -0.5502901673316956, -0.1983923316001892, 0.030094891786575317, 0.6490492820739746, -0.1363765299320221, 0.4705221354961395, 0.5784696936607361, -0.16421900689601898, 0.45020419359207153, 0.19077247381210327, -0.2810804843902588, 0.41436392068862915],
                absoluteSum: 4.9290735721588135),
    ]

    func testTorchaudioDefaultMatchesTransformsResample() {
        for fixture in torchaudioFixtures {
            let output = resampleTorchaudio(noise(fixture.count), fromRate: fixture.from, toRate: fixture.to)
            check(output, against: fixture, accuracy: 4e-6)
        }
    }

    /// `sinc_interp_kaiser` at width 64 and rolloff 0.9475937167399596, torchaudio's
    /// stated equivalent of `kaiser_best`.
    private let torchaudioKaiserFixtures: [Fixture] = [
        Fixture(from: 48000, to: 16000, count: 3000, frames: 1000,
                indices: [0, 1, 2, 3, 4, 5, 500, 501, 502, 503, 504, 505, 994, 995, 996, 997, 998, 999],
                values: [-0.23049885034561157, -0.32906845211982727, -0.013634903356432915, -0.44971752166748047, -0.20399825274944305, 0.4264719784259796, -0.2927224040031433, -0.726167619228363, 0.4658840000629425, 0.0558299794793129, -0.332831472158432, -0.2602808475494385, 0.39368221163749695, 0.042772144079208374, 0.0049364566802978516, 0.2640075385570526, -0.30887848138809204, 0.20183895528316498],
                absoluteSum: 257.94541430985555),
        Fixture(from: 44100, to: 16000, count: 3001, frames: 1089,
                indices: [0, 1, 2, 3, 4, 5, 544, 545, 546, 547, 548, 549, 1083, 1084, 1085, 1086, 1087, 1088],
                values: [-0.14416371285915375, -0.48122838139533997, 0.13505390286445618, -0.4970179796218872, -0.2501286268234253, 0.08784374594688416, -0.1937551200389862, -0.783642053604126, 0.04473685473203659, 0.47575610876083374, -0.31372708082199097, -0.23435598611831665, 0.002292994176968932, -0.04686995968222618, 0.3700663149356842, -0.3413641154766083, 0.14490091800689697, -0.058006223291158676],
                absoluteSum: 295.5761474134051),
        Fixture(from: 16000, to: 24000, count: 2000, frames: 3000,
                indices: [0, 1, 2, 3, 4, 5, 1500, 1501, 1502, 1503, 1504, 1505, 2994, 2995, 2996, 2997, 2998, 2999],
                values: [0.005428120959550142, 0.15408280491828918, -0.19891811907291412, -0.9603695273399353, -0.9832918047904968, -0.3797024190425873, 0.6030213236808777, -0.581691563129425, -0.018727369606494904, 0.725898265838623, 0.3016667068004608, -0.03076002188026905, 0.38111624121665955, 0.7257195115089417, 0.5659830570220947, -0.44210875034332275, -1.0311238765716553, -0.5634987950325012],
                absoluteSum: 1424.65237431461),
    ]

    func testTorchaudioKaiserMatchesTransformsResample() {
        for fixture in torchaudioKaiserFixtures {
            let output = resampleTorchaudio(
                noise(fixture.count), fromRate: fixture.from, toRate: fixture.to,
                lowpassFilterWidth: 64, rolloff: 0.9475937167399596, method: .sincInterpKaiser())
            check(output, against: fixture, accuracy: 1e-5)
        }
    }

    private let ffmpegFixtures: [Fixture] = [
        Fixture(from: 48000, to: 16000, count: 3000, frames: 1000,
                indices: [0, 1, 2, 3, 4, 5, 500, 501, 502, 503, 504, 505, 994, 995, 996, 997, 998, 999],
                values: [-0.40382498502731323, -0.25083091855049133, -0.05669010803103447, -0.42709195613861084, -0.21288463473320007, 0.42541080713272095, -0.3043394982814789, -0.7133103609085083, 0.45267990231513977, 0.06865283846855164, -0.3447665572166443, -0.2495424598455429, 0.39923104643821716, 0.0354502908885479, 0.01338496245443821, 0.25565481185913086, -0.3024890422821045, 0.2000487595796585],
                absoluteSum: 258.73907871183474),
        Fixture(from: 44100, to: 16000, count: 3001, frames: 1089,
                indices: [0, 1, 2, 3, 4, 5, 544, 545, 546, 547, 548, 549, 1083, 1084, 1085, 1086, 1087, 1088],
                values: [-0.23240457475185394, -0.44590505957603455, 0.12058953195810318, -0.4979187846183777, -0.23541566729545593, 0.05996035411953926, -0.14437831938266754, -0.8339231014251709, 0.09644129127264023, 0.42236945033073425, -0.2587105631828308, -0.2906070649623871, -0.014410354197025299, -0.029239607974886894, 0.3527336120605469, -0.32727617025375366, 0.1422274112701416, -0.10458768159151077],
                absoluteSum: 296.776644287369),
        Fixture(from: 24000, to: 16000, count: 2401, frames: 1601,
                indices: [0, 1, 2, 3, 4, 5, 800, 801, 802, 803, 804, 805, 1595, 1596, 1597, 1598, 1599, 1600],
                values: [0.20657062530517578, -0.46420884132385254, -0.8267991542816162, 0.14803756773471832, 0.5736473798751831, -0.9897992014884949, -0.7557042241096497, 0.015416503883898258, 0.022044232115149498, -0.2800304591655731, -0.7252000570297241, -0.0038576526567339897, 0.42914459109306335, 0.24272820353507996, -0.5065476894378662, -0.0963117852807045, -0.8367471694946289, -0.04061067849397659],
                absoluteSum: 595.9677468921145),
        Fixture(from: 22050, to: 16000, count: 2207, frames: 1602,
                indices: [0, 1, 2, 3, 4, 5, 801, 802, 803, 804, 805, 806, 1596, 1597, 1598, 1599, 1600, 1601],
                values: [0.2996334433555603, -0.47833532094955444, -0.7830247282981873, -0.23713669180870056, 0.7751204371452332, -0.4283876121044159, 1.0569318532943726, 0.7836562395095825, 0.8804236650466919, 0.5214490294456482, -0.652591347694397, 0.30991828441619873, -0.6336652636528015, -0.24032817780971527, -0.3366120159626007, -0.23527741432189941, -0.759822428226471, 0.3723633587360382],
                absoluteSum: 627.7996906671324),
        Fixture(from: 96000, to: 16000, count: 3005, frames: 501,
                indices: [0, 1, 2, 3, 4, 5, 250, 251, 252, 253, 254, 255, 495, 496, 497, 498, 499, 500],
                values: [-0.2333785742521286, -0.291924387216568, -0.08198107033967972, 0.3185902535915375, 0.30894631147384644, 0.20444637537002563, -0.4860376715660095, 0.03538176044821739, -0.10817565023899078, -0.44281381368637085, -0.14260579645633698, 0.33499598503112793, 0.3588317036628723, -0.48068660497665405, 0.11774463951587677, 0.08890169113874435, 0.0004068993730470538, -0.2159578949213028],
                absoluteSum: 89.39936114914599),
        Fixture(from: 8000, to: 16000, count: 1500, frames: 3000,
                indices: [0, 1, 2, 3, 4, 5, 1500, 1501, 1502, 1503, 1504, 1505, 2994, 2995, 2996, 2997, 2998, 2999],
                values: [0.04080533981323242, 0.0844465047121048, 0.033095598220825195, -0.3590647876262665, -0.9136884212493896, -1.1032679080963135, 0.6603795289993286, 1.0635530948638916, 0.8952188491821289, 0.7571238279342651, 0.7580634355545044, 0.579754650592804, -0.033274054527282715, -0.45044973492622375, -0.8909331560134888, -0.7073221802711487, -0.028525948524475098, 0.3515220284461975],
                absoluteSum: 1445.3531833617017),
        Fixture(from: 16000, to: 24000, count: 2000, frames: 3000,
                indices: [0, 1, 2, 3, 4, 5, 1500, 1501, 1502, 1503, 1504, 1505, 2994, 2995, 2996, 2997, 2998, 2999],
                values: [0.04080533981323242, 0.09426584094762802, -0.18996165692806244, -0.9136884212493896, -1.0296733379364014, -0.3880859613418579, 0.8607660531997681, -0.6985453367233276, -0.16564077138900757, 0.9833178520202637, 0.20012244582176208, -0.18647944927215576, 0.36348044872283936, 0.7413137555122375, 0.5586252212524414, -0.4556010961532593, -0.9566299915313721, -0.7712374925613403],
                absoluteSum: 1454.3174935337156),
        Fixture(from: 16000, to: 44100, count: 1203, frames: 3316,
                indices: [0, 1, 2, 3, 4, 5, 1658, 1659, 1660, 1661, 1662, 1663, 3310, 3311, 3312, 3313, 3314, 3315],
                values: [0.04080533981323242, 0.06847790628671646, 0.09289025515317917, -0.009224798530340195, -0.30657443404197693, -0.720920979976654, -0.2619817852973938, -0.4301621913909912, -0.43842071294784546, -0.3039724826812744, -0.11190519481897354, 0.09042365849018097, -0.44309088587760925, -0.2787472605705261, -0.033332183957099915, 0.22462505102157593, 0.38289785385131836, 0.3619975745677948],
                absoluteSum: 1598.774748762371),
        Fixture(from: 44100, to: 48000, count: 2000, frames: 2177,
                indices: [0, 1, 2, 3, 4, 5, 1088, 1089, 1090, 1091, 1092, 1093, 2171, 2172, 2173, 2174, 2175, 2176],
                values: [0.04080533981323242, 0.06140851229429245, -0.7471796870231628, -0.9651389122009277, -0.18586111068725586, -0.1755344122648239, 1.2875480651855469, -0.44759371876716614, 0.08428841829299927, 0.7267931699752808, -0.22024062275886536, 0.35775721073150635, 0.061439111828804016, 0.34736937284469604, 0.6096231341362, 0.5247452855110168, -0.7935166954994202, -0.8067679405212402],
                absoluteSum: 1058.087445905432),
    ]

    func testFFmpegDefaultMatchesFFmpeg() {
        for fixture in ffmpegFixtures {
            let output = resampleFFmpeg(noise(fixture.count), fromRate: fixture.from, toRate: fixture.to)
            check(output, against: fixture, accuracy: 4e-6)
        }
    }

    private struct SixteenBitFixture {
        let from: Int
        let to: Int
        let count: Int
        let frames: Int
        let indices: [Int]
        let values: [Int]
    }

    /// `ffmpeg -ar -f s16le` on the generator's output scaled by 0.25. Rounding to 16
    /// bits turns a difference of 1e-7 into a whole step for the few samples that sit
    /// on a rounding boundary, so one step is allowed.
    private let ffmpegSixteenBit: [SixteenBitFixture] = [
        SixteenBitFixture(from: 48000, to: 16000, count: 3000, frames: 1000, indices: [0, 1, 2, 3, 4, 5, 500, 501, 502, 503, 504, 505, 994, 995, 996, 997, 998, 999],
         values: [-3308, -2055, -464, -3499, -1744, 3485, -2493, -5843, 3708, 562, -2824, -2044, 3271, 290, 110, 2094, -2478, 1639]),
        SixteenBitFixture(from: 44100, to: 16000, count: 3001, frames: 1089, indices: [0, 1, 2, 3, 4, 5, 544, 545, 546, 547, 548, 549, 1083, 1084, 1085, 1086, 1087, 1088],
         values: [-1904, -3653, 988, -4079, -1929, 491, -1183, -6831, 790, 3460, -2119, -2381, -118, -240, 2890, -2681, 1165, -857]),
        SixteenBitFixture(from: 8000, to: 16000, count: 1500, frames: 3000, indices: [0, 1, 2, 3, 4, 5, 1500, 1501, 1502, 1503, 1504, 1505, 2994, 2995, 2996, 2997, 2998, 2999],
         values: [334, 692, 271, -2941, -7485, -9038, 5410, 8713, 7334, 6202, 6210, 4749, -273, -3690, -7299, -5794, -234, 2880]),
    ]

    func testFFmpegSixteenBitOutput() {
        for fixture in ffmpegSixteenBit {
            let input = noise(fixture.count).map { $0 * 0.25 }
            let output = roundedToInt16Scale(resampleFFmpeg(input, fromRate: fixture.from, toRate: fixture.to))
            XCTAssertEqual(output.count, fixture.frames)
            guard output.count == fixture.frames else { continue }
            var identical = 0
            for (index, expected) in zip(fixture.indices, fixture.values) {
                let got = Int((output[index] * 32768).rounded())
                XCTAssertLessThanOrEqual(abs(got - expected), 1, "\(fixture.from) -> \(fixture.to), sample \(index)")
                if got == expected { identical += 1 }
            }
            XCTAssertGreaterThanOrEqual(identical, fixture.indices.count - 1)
        }
    }

    // MARK: - Frame counts

    private struct FrameCounts {
        let from: Int
        let to: Int
        let frames: [Int]
    }

    /// Frame counts of `transforms.Resample` for 1000 to 1015 input samples.
    private let torchaudioFrameCounts: [FrameCounts] = [
        FrameCounts(from: 48000, to: 16000, frames: [334, 334, 334, 335, 335, 335, 336, 336, 336, 337, 337, 337, 338, 338, 338, 339]),
        FrameCounts(from: 44100, to: 16000, frames: [363, 364, 364, 364, 365, 365, 365, 366, 366, 367, 367, 367, 368, 368, 368, 369]),
        FrameCounts(from: 16000, to: 24000, frames: [1500, 1502, 1503, 1505, 1506, 1508, 1509, 1511, 1512, 1514, 1515, 1517, 1518, 1520, 1521, 1523]),
        FrameCounts(from: 48000, to: 44100, frames: [919, 920, 921, 922, 923, 924, 925, 926, 927, 928, 928, 929, 930, 931, 932, 933]),
    ]

    func testTorchaudioFrameCounts() {
        for sweep in torchaudioFrameCounts {
            for (offset, expected) in sweep.frames.enumerated() {
                let count = 1000 + offset
                let output = resampleTorchaudio(
                    [Float](repeating: 0, count: count), fromRate: sweep.from, toRate: sweep.to)
                XCTAssertEqual(output.count, expected, "\(sweep.from) -> \(sweep.to), \(count) samples")
            }
        }
    }

    /// Frame counts of `ffmpeg -ar` for the same lengths. FFmpeg writes
    /// `ceil(count * to / from)` frames or one fewer; the function always returns the
    /// former.
    private let ffmpegFrameCounts: [FrameCounts] = [
        FrameCounts(from: 48000, to: 16000, frames: [333, 334, 334, 334, 335, 335, 335, 336, 336, 336, 337, 337, 337, 338, 338, 338]),
        FrameCounts(from: 44100, to: 16000, frames: [363, 363, 364, 364, 364, 365, 365, 366, 366, 366, 367, 367, 367, 368, 368, 368]),
        FrameCounts(from: 16000, to: 24000, frames: [1500, 1502, 1503, 1505, 1506, 1508, 1509, 1511, 1512, 1514, 1515, 1517, 1518, 1520, 1521, 1523]),
        FrameCounts(from: 48000, to: 44100, frames: [919, 920, 920, 922, 923, 924, 925, 926, 927, 928, 928, 929, 930, 931, 931, 933]),
    ]

    func testFFmpegFrameCounts() {
        for sweep in ffmpegFrameCounts {
            var fewer = 0
            for (offset, ffmpegFrames) in sweep.frames.enumerated() {
                let count = 1000 + offset
                let output = resampleFFmpeg(noise(count), fromRate: sweep.from, toRate: sweep.to)
                let ceiling = (count * sweep.to + sweep.from - 1) / sweep.from
                XCTAssertEqual(output.count, ceiling, "\(sweep.from) -> \(sweep.to), \(count) samples")
                XCTAssertTrue(
                    output.count == ffmpegFrames || output.count == ffmpegFrames + 1,
                    "\(sweep.from) -> \(sweep.to), \(count) samples: \(output.count) against \(ffmpegFrames)")
                if output.count != ffmpegFrames { fewer += 1 }
            }
            XCTAssertLessThan(fewer, sweep.frames.count / 2)
        }
    }

    // MARK: - Engine against a scalar implementation

    /// The value of the extended signal at `index`, found by walking the mirror one
    /// sample at a time instead of by a modulus.
    private func extended(
        _ samples: [Float], at index: Int, leading: EdgeExtension, trailing: EdgeExtension
    ) -> Double {
        if index >= 0 && index < samples.count { return Double(samples[index]) }
        let rule = index < 0 ? leading : trailing
        if case .zeros = rule { return 0 }
        var position = index < 0 ? 0 : samples.count - 1
        var direction = index < 0 ? 1 : -1
        var steps = index < 0 ? -index : index - (samples.count - 1)
        var repeatsEdge = false
        if case .mirrorRepeatingEdge = rule {
            repeatsEdge = true
            steps -= 1
        }
        while steps > 0 {
            let next = position + direction
            if next < 0 || next >= samples.count {
                direction = -direction
                if repeatsEdge || samples.count == 1 { steps -= 1 }
                continue
            }
            position = next
            steps -= 1
        }
        return Double(samples[position])
    }

    private func scalarApply(
        _ table: PhaseTable, to samples: [Float], outputCount: Int,
        leading: EdgeExtension, trailing: EdgeExtension
    ) -> [Float] {
        (0..<outputCount).map { k in
            let frame = k / table.up
            let phase = k % table.up
            var sum = 0.0
            for j in 0..<table.taps {
                let index = frame * table.down + table.offsets[phase] + j
                sum += table.rows[phase * table.taps + j]
                    * extended(samples, at: index, leading: leading, trailing: trailing)
            }
            return Float(sum)
        }
    }

    func testEngineMatchesScalarImplementation() {
        let tables: [PhaseTable] = [
            torchaudioTable(orig: 3, new: 1, lowpassFilterWidth: 6, rolloff: 0.99, method: .sincInterpHann, phases: 1),
            torchaudioTable(orig: 441, new: 160, lowpassFilterWidth: 6, rolloff: 0.99, method: .sincInterpHann, phases: 160),
            torchaudioTable(orig: 2, new: 3, lowpassFilterWidth: 6, rolloff: 0.99, method: .sincInterpHann, phases: 3),
            ffmpegTable(up: 1, down: 3, filterSize: 32, cutoff: 0.97, kaiserBeta: 9, phases: 1),
            ffmpegTable(up: 160, down: 441, filterSize: 32, cutoff: 0.97, kaiserBeta: 9, phases: 160),
            ffmpegTable(up: 3, down: 2, filterSize: 32, cutoff: 0.97, kaiserBeta: 9, phases: 3),
        ]
        let extensions: [(EdgeExtension, EdgeExtension, Bool)] = [
            (.zeros, .zeros, true), (.mirror, .mirrorRepeatingEdge, true), (.mirrorRepeatingEdge, .mirror, false),
        ]
        // Lengths below, at and above a filter's length, and one that spans several blocks.
        let short = [1, 2, 3, 7, 31, 32, 33, 99, 100, 101, 1000]
        let long = 2 * PhaseTable.blockInputSamples + 12_345
        for table in tables {
            for (leading, trailing, includeLong) in extensions {
                for length in short + (includeLong ? [long] : []) {
                    let input = noise(length, seed: UInt32(length))
                    let outputCount = (length * table.up + table.down - 1) / table.down
                    let fast = table.apply(to: input, outputCount: outputCount, leading: leading, trailing: trailing)
                    let slow = scalarApply(table, to: input, outputCount: outputCount, leading: leading, trailing: trailing)
                    XCTAssertEqual(fast.count, slow.count)
                    var worst: Float = 0
                    for (a, b) in zip(fast, slow) { worst = max(worst, abs(a - b) / max(abs(b), 1e-3)) }
                    XCTAssertLessThan(
                        worst, 4e-7, "up \(table.up) down \(table.down) taps \(table.taps) length \(length)")
                }
            }
        }
    }

    func testEdgeExtensionSource() {
        // a b c mirrored: b c b a b c ...; with the edge repeated: a b c c b a a b ...
        XCTAssertEqual((1...8).map { EdgeExtension.mirror.source(distance: $0, count: 3) }, [1, 2, 1, 0, 1, 2, 1, 0])
        XCTAssertEqual(
            (1...8).map { EdgeExtension.mirrorRepeatingEdge.source(distance: $0, count: 3) },
            [0, 1, 2, 2, 1, 0, 0, 1])
        XCTAssertEqual((1...4).map { EdgeExtension.mirror.source(distance: $0, count: 1) }, [0, 0, 0, 0])
        XCTAssertEqual((1...4).map { EdgeExtension.mirrorRepeatingEdge.source(distance: $0, count: 1) }, [0, 0, 0, 0])
        XCTAssertEqual((1...5).map { EdgeExtension.mirror.source(distance: $0, count: 2) }, [1, 0, 1, 0, 1])
        XCTAssertNil(EdgeExtension.zeros.source(distance: 1, count: 3))
    }

    // MARK: - Properties

    func testLinearity() {
        let x = noise(4000, seed: 1)
        let y = noise(4000, seed: 2)
        let mixed = zip(x, y).map { 0.5 * $0 - 0.25 * $1 }
        for (from, to) in [(48000, 16000), (44100, 16000), (16000, 24000)] {
            let resamplers: [([Float]) -> [Float]] = [
                { resampleTorchaudio($0, fromRate: from, toRate: to) },
                { resampleFFmpeg($0, fromRate: from, toRate: to) },
            ]
            for resample in resamplers {
                let (rx, ry, rm) = (resample(x), resample(y), resample(mixed))
                for i in 0..<rm.count {
                    XCTAssertEqual(rm[i], 0.5 * rx[i] - 0.25 * ry[i], accuracy: 2e-6)
                }
            }
        }
    }

    /// Delaying the input by a whole number of periods delays the output by the same
    /// number of periods. torchaudio reads zeros before the first sample, so there the
    /// outputs are equal sample for sample.
    func testShiftByWholePeriods() {
        for (from, to, down, up) in [(48000, 16000, 3, 1), (44100, 16000, 441, 160), (16000, 24000, 2, 3)] {
            let x = noise(3000, seed: 7)
            let periods = 5
            let delayed = [Float](repeating: 0, count: periods * down) + x
            let a = resampleTorchaudio(x, fromRate: from, toRate: to)
            let b = resampleTorchaudio(delayed, fromRate: from, toRate: to)
            XCTAssertEqual(b.count, a.count + periods * up)
            XCTAssertEqual(Array(b[(periods * up)...]), a, "\(from) -> \(to)")

            // FFmpeg mirrors the start, so compare away from it.
            let c = resampleFFmpeg(x, fromRate: from, toRate: to)
            let d = resampleFFmpeg(delayed, fromRate: from, toRate: to)
            let skip = 200
            XCTAssertEqual(Array(d[(periods * up + skip)...]), Array(c[skip...]), "\(from) -> \(to)")
        }
    }

    /// A constant passes both filters. FFmpeg mirrors the signal at both ends, so there
    /// it holds for every sample; torchaudio's kernel is not normalised and its ends
    /// read zeros.
    func testConstantInput() {
        let x = [Float](repeating: 0.25, count: 4000)
        for (from, to) in [(48000, 16000), (44100, 16000), (16000, 24000)] {
            for value in resampleFFmpeg(x, fromRate: from, toRate: to) {
                XCTAssertEqual(value, 0.25, accuracy: 2e-5)
            }
            let torch = resampleTorchaudio(x, fromRate: from, toRate: to)
            for value in torch[200..<(torch.count - 200)] {
                XCTAssertEqual(value, 0.25, accuracy: 2e-3)
            }
        }
    }

    /// Levels measured for the two filters at 48 to 16 kHz: a 2 kHz tone passes
    /// unchanged; a 10 kHz tone, above the output Nyquist frequency, is attenuated far
    /// less by torchaudio's short Hann window than by FFmpeg's filter.
    func testPassbandAndStopbandLevels() {
        let count = 48000
        let inside = tone(2000, rate: 48000, count: count)
        let above = tone(10000, rate: 48000, count: count)
        let level = rootMeanSquare(inside[...])

        let torchInside = resampleTorchaudio(inside, fromRate: 48000, toRate: 16000)
        let torchAbove = resampleTorchaudio(above, fromRate: 48000, toRate: 16000)
        XCTAssertEqual(20 * log10(rootMeanSquare(torchInside[1000..<15000]) / level), 0, accuracy: 0.02)
        let torchRejection = 20 * log10(rootMeanSquare(torchAbove[1000..<15000]) / level)
        XCTAssertLessThan(torchRejection, -15)
        XCTAssertGreaterThan(torchRejection, -60)

        let ffmpegInside = resampleFFmpeg(inside, fromRate: 48000, toRate: 16000)
        let ffmpegAbove = resampleFFmpeg(above, fromRate: 48000, toRate: 16000)
        XCTAssertEqual(20 * log10(rootMeanSquare(ffmpegInside[1000..<15000]) / level), 0, accuracy: 0.005)
        XCTAssertLessThan(20 * log10(rootMeanSquare(ffmpegAbove[1000..<15000]) / level), -45)
    }

    // MARK: - Limits of the arguments

    func testEqualRatesEmptyInputAndInvalidRates() {
        let x = noise(10)
        XCTAssertEqual(resampleTorchaudio(x, fromRate: 16000, toRate: 16000), x)
        XCTAssertEqual(resampleFFmpeg(x, fromRate: 16000, toRate: 16000), x)
        XCTAssertEqual(resampleTorchaudio([], fromRate: 48000, toRate: 16000), [])
        XCTAssertEqual(resampleFFmpeg([], fromRate: 48000, toRate: 16000), [])
        XCTAssertEqual(resampleTorchaudio(x, fromRate: 0, toRate: 16000), x)
        XCTAssertEqual(resampleFFmpeg(x, fromRate: 16000, toRate: -1), x)
    }

    /// Rates are reduced by their common divisor, so a pair and its multiples give the
    /// same output.
    func testRatesAreReduced() {
        let x = noise(2000, seed: 3)
        XCTAssertEqual(
            resampleTorchaudio(x, fromRate: 48000, toRate: 16000),
            resampleTorchaudio(x, fromRate: 3, toRate: 1))
        XCTAssertEqual(
            resampleFFmpeg(x, fromRate: 44100, toRate: 16000),
            resampleFFmpeg(x, fromRate: 441, toRate: 160))
    }

    /// Inputs shorter than the filter. FFmpeg writes nothing for these; the function
    /// returns the usual number of frames, all finite and bounded by the input.
    func testInputsShorterThanTheFilter() {
        for count in 1...8 {
            let x = noise(count, seed: UInt32(count))
            let peak = x.map { abs($0) }.max()!
            for (from, to) in [(48000, 16000), (44100, 16000), (16000, 24000)] {
                let ffmpeg = resampleFFmpeg(x, fromRate: from, toRate: to)
                XCTAssertEqual(ffmpeg.count, (count * to + from - 1) / from)
                XCTAssertTrue(ffmpeg.allSatisfy { $0.isFinite && abs($0) <= peak * 1.5 })
                let torch = resampleTorchaudio(x, fromRate: from, toRate: to)
                XCTAssertTrue(torch.allSatisfy { $0.isFinite && abs($0) <= peak * 1.5 })
            }
        }
    }

    /// 44,099 Hz to 16 kHz reduces to 16,000 phases. Only the phases the output uses
    /// are built, and the result equals the one from a complete table.
    func testRatioWithManyPhases() {
        let x = noise(300, seed: 11)
        let (up, down) = (16000, 44099)
        let outputCount = (x.count * up + down - 1) / down
        XCTAssertEqual(PhaseTable.phasesToBuild(up: up, outputCount: outputCount), outputCount)
        XCTAssertEqual(PhaseTable.phasesToBuild(up: 160, outputCount: 5), 160)

        let complete = ffmpegTable(up: up, down: down, filterSize: 32, cutoff: 0.97, kaiserBeta: 9, phases: up)
        XCTAssertEqual(
            resampleFFmpeg(x, fromRate: 44099, toRate: 16000),
            complete.apply(to: x, outputCount: outputCount, leading: .mirror, trailing: .mirrorRepeatingEdge))

        let completeTorch = torchaudioTable(
            orig: down, new: up, lowpassFilterWidth: 6, rolloff: 0.99, method: .sincInterpHann, phases: up)
        let torch = resampleTorchaudio(x, fromRate: 44099, toRate: 16000)
        XCTAssertEqual(
            torch, completeTorch.apply(to: x, outputCount: torch.count, leading: .zeros, trailing: .zeros))
    }

    // MARK: - Cache and concurrency

    func testTablesAreCachedPerRatePairAndOptions() {
        let cache = PhaseTableCache.shared
        cache.removeAll()
        let x = noise(500)
        _ = resampleTorchaudio(x, fromRate: 44100, toRate: 16000)
        XCTAssertEqual(cache.count, 1)
        _ = resampleTorchaudio(x, fromRate: 44100, toRate: 16000)
        _ = resampleTorchaudio(x, fromRate: 88200, toRate: 32000)
        XCTAssertEqual(cache.count, 1)
        _ = resampleTorchaudio(x, fromRate: 44100, toRate: 16000, rolloff: 0.95)
        _ = resampleTorchaudio(x, fromRate: 44100, toRate: 16000, method: .sincInterpKaiser())
        _ = resampleFFmpeg(x, fromRate: 44100, toRate: 16000)
        XCTAssertEqual(cache.count, 4)
        // Too many phases to keep.
        _ = resampleFFmpeg(x, fromRate: 44099, toRate: 16000)
        XCTAssertEqual(cache.count, 4)
        // The oldest entries leave once the capacity is passed.
        for rate in [8000, 11025, 12000, 22050, 24000, 32000] {
            _ = resampleFFmpeg(x, fromRate: rate, toRate: 16000)
        }
        XCTAssertEqual(cache.count, 8)
        cache.removeAll()
        XCTAssertEqual(cache.count, 0)
    }

    func testConcurrentCallsAgree() {
        PhaseTableCache.shared.removeAll()
        let x = noise(20_000, seed: 5)
        let expectedTorch = resampleTorchaudio(x, fromRate: 44100, toRate: 16000)
        let expectedFFmpeg = resampleFFmpeg(x, fromRate: 44100, toRate: 16000)
        PhaseTableCache.shared.removeAll()
        let lock = NSLock()
        var mismatches = 0
        DispatchQueue.concurrentPerform(iterations: 16) { iteration in
            let equal = iteration % 2 == 0
                ? resampleTorchaudio(x, fromRate: 44100, toRate: 16000) == expectedTorch
                : resampleFFmpeg(x, fromRate: 44100, toRate: 16000) == expectedFFmpeg
            if !equal {
                lock.lock()
                mismatches += 1
                lock.unlock()
            }
        }
        XCTAssertEqual(mismatches, 0)
    }

    // MARK: - Helpers

    func testRoundedToInt16Scale() {
        // Ties go to the even step; values outside the 16-bit range are clipped.
        let step: Float = 1.0 / 32768
        let input: [Float] = [0, step, 1.4 * step, 1.5 * step, 2.5 * step, -1.5 * step, -1, 1, -2, 2]
        let expected: [Float] = [0, step, step, 2 * step, 2 * step, -2 * step, -1, 32767 * step, -1, 32767 * step]
        XCTAssertEqual(roundedToInt16Scale(input), expected)
        XCTAssertEqual(roundedToInt16Scale([]), [])
    }

    func testBesselSeries() {
        // I0 at 0, 1, 9 and 14.769656459379492, from scipy.special.i0.
        XCTAssertEqual(besselI0Series(0), 1)
        XCTAssertEqual(besselI0Series(1), 1.2660658777520082, accuracy: 1e-14)
        XCTAssertEqual(besselI0Series(9), 1093.5883545113745, accuracy: 1e-9)
        XCTAssertEqual(besselI0Series(14.769656459379492) / 271903.6406814566, 1, accuracy: 1e-13)
    }

    func testDesignConstants() {
        XCTAssertEqual(
            ResamplerDesign.mlxAudio,
            ResamplerDesign(zeroCrossings: 64, beta: 14.769656459379492, rolloff: 0.9475937167399596))
        // Kaiser's formulas for a 126.4 dB stopband and a transition from 0.913 to 1.0.
        let attenuation = 6.0206 * 21
        let design = ResamplerDesign.soxrHQSpecification
        XCTAssertEqual(design.beta, 0.1102 * (attenuation - 8.7), accuracy: 1e-6)
        XCTAssertEqual(design.rolloff, (0.913 + 1.0) / 2, accuracy: 1e-12)
        let length = (attenuation - 7.95) / (2.285 * Double.pi * (1.0 - 0.913))
        XCTAssertEqual(design.zeroCrossings, Int((length / 2).rounded()))
    }
}
