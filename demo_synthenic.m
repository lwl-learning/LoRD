clc, clear, close all;

% --- Global settings
addpath("ClusteringMeasure\");
rng("default");                             % for reproducibility
opts = struct("t_max", 4e3, "b_max", 1e3, "s_max", 1e3, "delta_v", 1e-4, "delta_d", 1e-5, "delta_s", 1e-16);
numInitTest = 50;
alg = "LoRD";                               % "LoRD" or "BLoRD"
mu_select = "gnd";                          % uni or gnd

npi = [20, 40, 60, 80];                     % n \times \pi
[n, k] = deal(sum(npi), size(npi, 2));
hp = struct("tau", min(2 * n^(-0.24), 1));

gnd = repelem(1:k, npi);                    % ground-truth
u = 2 * [-1, 1; 1, 1; -1, -1; 1, -1];       % The center of each Gaussian distribution
s = [0.5; 1; 1; 1.5];                       % The scale of covariance matrix of each Gaussian distribution
W = [u - 2 * s, 4 * [s, s]];

if mu_select == "gnd"
    mu = sqrt(npi' ./ sum(npi, 2));         % ground-truth class prior probability
elseif mu_select == "uni"
    mu = ones(k, 1) / sqrt(k);              % uniform class prior probability
end

% --- Generate samples
getSample = @(j) mvnrnd(u(j, :), s(j) ^ 2 * [1, 1], npi(j))';
X = [getSample(1), getSample(2), getSample(3), getSample(4)];
S = X' * X;

% --- Initialization
V0 = cell(numInitTest, 1);
for i = 1:numInitTest
    V0{i} = rand(n, k);
end

%% train LoRD
% --- Model training
[V, losses] = deal(cell(numInitTest, 1));
if alg == "LoRD"
    parfor i = 1:numInitTest
        [V{i}, losses{i}] = LoRD(S, mu, V0{i}, opts);
    end
elseif alg == "BLoRD"
    [V, losses, deltaVars, b] = deal(cell(numInitTest, 1));
    parfor i = 1:numInitTest
        [V{i}, losses{i}] = BLoRD(S, mu, V0{i}, opts, hp);
    end
end

% --- Clustering metrics
[ACC, NMI, PUR, F1] = deal(zeros(numInitTest, 1));
for i = 1:numInitTest
    [~, Y] = max(V{i} .* mu', [], 2);
    
    ACC(i) = sum(gnd == bestMap(gnd, Y)') / n;
    [~, NMI(i)] = compute_nmi(gnd, Y);
    PUR(i) = purity(k, Y, gnd);
    F1(i) = compute_f(gnd', Y);
end

% --- Select the result corresponds to minimal or maximal loss
finalLosses = cellfun(@(l) l(end), losses);
if alg == "LoRD"
    [~, idx] = min(finalLosses);
elseif alg == "BLoRD"
    [~, idx] = max(finalLosses);
end

% --- report the result corresponds to minimal or maximal loss
disp(alg + ":");
disp("ACC = " + num2str(ACC(idx)));
disp("NMI = " + num2str(NMI(idx)));
disp("PUR = " + num2str(PUR(idx)));
disp("F1 = " + num2str(F1(idx)));


%% Visualization
colors = [0 0.4470 0.7410; 0.8500 0.3250 0.0980; 0.9290 0.6940 0.1250; 0.4940 0.1840 0.5560];

fig = figure(Name="Samples", Color=[1, 1, 1], Units="centimeters", Position=[1, 1, 10, 5]);
tiledlayout(fig, 1, 2, TileSpacing="tight", Padding="tight");
set(fig, "defaultAxesFontName", "Times New Roman");
set(fig, "defaultAxesFontSize", 10);
set(fig, "defaultAxesBox", "on");
set(fig, "defaultAxesNextPlot", "add");
set(fig, "defaultAxesXTickMode", "manual");
set(fig, "defaultAxesYTickMode", "manual");
set(fig, "defaultTextInterpreter", "latex");

% --- sample point cloud
ax = nexttile(1);
scatter(ax, X(1, :), X(2, :), 20, colors(gnd, :), "filled");
rectangle(ax, 'Position', W(1, :), 'Curvature', [1 1], 'EdgeColor', "#0072BD");
rectangle(ax, 'Position', W(2, :), 'Curvature', [1 1], 'EdgeColor', "#D95319");
rectangle(ax, 'Position', W(3, :), 'Curvature', [1 1], 'EdgeColor', "#EDB120");
rectangle(ax, 'Position', W(4, :), 'Curvature', [1 1], 'EdgeColor', "#7E2F8E");
axis(ax, "equal"); xlim(ax, [-5, 6]); ylim(ax, [-6, 5]); title("Samples Data");

[Y, C] = max(V{idx} .* mu', [], 2);
ax = nexttile(2);
scatter(ax, X(1, C == 1), X(2, C == 1), 15, "filled", "AlphaData", Y(C == 1), "MarkerFaceAlpha", "flat");
scatter(ax, X(1, C == 2), X(2, C == 2), 15, "filled", "AlphaData", Y(C == 2), "MarkerFaceAlpha", "flat");
scatter(ax, X(1, C == 3), X(2, C == 3), 15, "filled", "AlphaData", Y(C == 3), "MarkerFaceAlpha", "flat");
scatter(ax, X(1, C == 4), X(2, C == 4), 15, "filled", "AlphaData", Y(C == 4), "MarkerFaceAlpha", "flat");
axis(ax, "equal"); xlim(ax, [-5, 6]); ylim(ax, [-6, 5]); title("Learning result");