#
# This is a Shiny web application. You can run the application by clicking
# the 'Run App' button above.
#
# Find out more about building applications with Shiny here:
#
#    https://shiny.posit.co/
#
# Shiny app developed by Derrick DeVilbiss (Neuroscience) for DS501 Case Study 3
# at Worcester Polytechnic Institute.
# Developed using online tutorials, R documentation, and generative AI
#

library(shiny)
library(tidyverse)
library(ranger)
library(DT)
library(bslib)
library(janitor)
library(reshape2)
library(rsconnect)

# load dataset
PDdata <- read.csv("parkinsons_updrs.data")

# clean column names
names(PDdata)[1] <- "subject_id"
PDdata <- clean_names(PDdata)

# prerequisite variables
vocal_variables <- names(PDdata)[7:length(PDdata)]

correlation_matrix <- cor(
  select(PDdata, all_of(vocal_variables), motor_updrs),
  use = "complete.obs"
)
correlation_data <- melt(correlation_matrix)

# prepare modeling dataset
model <- PDdata |>
  select(
    subject_id,
    motor_updrs,
    all_of(vocal_variables)
  ) |>
  drop_na()

# split participants into training and testing groups
set.seed(86) # favorite number!

subject_ids <- unique(model$subject_id)

test_ids <- sample(
  subject_ids,
  size = ceiling(0.2 * length(subject_ids))
) # testing only on 20% of participants

train_data <- model |> 
  filter(!subject_id %in% test_ids)

test_data <- model |> 
  filter(subject_id %in% test_ids)

# removing participant id from model predictors
training_data <- train_data |> select(-subject_id)
testing_data <- test_data |> select(-subject_id)

# -----------------------------
# USER INTERFACE
# -----------------------------

ui <- fluidPage(
  titlePanel("Parkinson's Disease Voice Analysis"),
  
  tabsetPanel(
    
    # overview information
    tabPanel(
      "Overview & Data Exploration",
      
      h3("Project Overview"),
      p("Exploring vocal biomarkers to predict motor symptom severity in Parkinson's disease."),
      
      h3("Dataset Description"),
      p("This application uses the Parkinson's Disease Telemonitoring dataset 
  developed by Tsanas and Little in 2009."),
      
      p("The dataset contains 5,875 voice recordings collected from 42 
  individuals with Parkinson's disease. Each recording includes 
  measurements of each of the participants vocal characteristics, 
  alongside clinical  assessments of their respective symptom 
  severity."),
      
      p("The goal of this project is to investigate whether vocal biomarkers 
  can be used to predict motor symptom severity, as measured by the 
  Motor Unified Parkinson's Disease Rating Scale (motor UPDRS)."),
      
      # organizing variables by category
      h3("Variable Definitions"),
      
      h4("Participant / Clinical Information"),
      p("subject_id - Unique participant identifier"),
      p("age - Participant age in years"),
      p("sex - Participant sex (0 = male, 1 = female)"),
      p("test_time - Time elapsed since recruitment, measured in days"),
      p("motor_updrs - Clinician-rated motor UPDRS score"),
      p("total_updrs - Clinician-rated total UPDRS score"),
      
      h4("Frequency Variation (Jitter)"),
      p("jitter - Local variation in fundamental frequency (%)"),
      p("jitter_abs - Absolute variation in fundamental frequency"),
      p("jitter_rap - Relative Average Perturbation"),
      p("jitter_ppq5 - Five-point Period Perturbation Quotient"),
      p("jitter_ddp - Difference of Differences of Periods"),
      
      h4("Amplitude Variation (Shimmer)"),
      p("shimmer - Local variation in vocal amplitude"),
      p("shimmer_d_b - Local shimmer expressed in decibels"),
      p("shimmer_apq3 - Three-point Amplitude Perturbation Quotient"),
      p("shimmer_apq5 - Five-point Amplitude Perturbation Quotient"),
      p("shimmer_apq11 - Eleven-point Amplitude Perturbation Quotient"),
      p("shimmer_dda - Difference of Differences of Amplitudes"),
      
      h4("Noise / Harmonic Characteristics"),
      p("nhr - Noise-to-Harmonics Ratio"),
      p("hnr - Harmonics-to-Noise Ratio"),
      
      h4("Nonlinear Vocal Characteristics"),
      p("rpde - Recurrence Period Density Entropy"),
      p("dfa - Detrended Fluctuation Analysis"),
      p("ppe - Pitch Period Entropy"),
      
      # data summaries & visualization
      h3("Dataset Summary"),
      p("Total recordings: ", textOutput("recording_count", inline = TRUE)),
      p("Unique participants: ", textOutput("participant_count", inline = TRUE)),
      p("Vocal predictors: ", textOutput("predictor_count", inline = TRUE)),
      
      h3("Dataset Preview"),
      DTOutput("data_table"),
      
      h3("Motor UPDRS Distribution"),
      plotOutput("motor_distribution"),
      
      h3("Vocal Biomarker Correlations"),
      plotOutput("correlation_heatmap")
    ),
    
    # machine learning & parameter tweaks
    tabPanel(
      "Machine Learning",
      
      h3("Machine Learning Methodology"),
      
      p("This app uses supervised machine learning because each voice recording 
      contains predictor values paired with a corresponding motor UPDRS score. 
      The nature of having a numerical result associated with predictive 
      variables makes supervised learning a good fit for this dataset."),
      
      p("This app also uses Random Forest regression to predict motor UPDRS 
      because it is a learning method that combines the predictions of multiple 
      decision trees. It can capture nonlinear relationships and interactions 
      between vocal characteristics without requiring a linear relationship 
      between predictive variables and the resulting outcome."),
      
      p("The model uses 16 voice measurements as predictive variables, including
      measures of jitter, shimmer, noise-to-harmonics ratio, harmonics-to-noise 
      ratio, and nonlinear vocal characteristics, while motor UPDRS is the 
      outcome variable."),
      
      p("Model performance is evaluated using a participant-level training and 
      testing split. Approximately 80% of participants are assigned to the 
      training set, while the remaining 20% are assigned to the testing set. 
      All recordings from a given participant are kept within the same group to 
      prevent participant overlap between the training and testing datasets."),
      
      h3("Random Forest Model"),
      
      numericInput(
        inputId = "num_trees",
        label = "Number of Trees (100 - 2000)",
        value = 500,
        min = 100,
        max = 2000
      ),
      
      numericInput(
        inputId = "mtry",
        label = "Number of Predictors (1 - 16)",
        value = 4,
        min = 1,
        max = 16
      ),
      
      numericInput(
        inputId = "min_node_size",
        label = "Minimum Node Size (1 -50)",
        value = 5,
        min = 1,
        max = 50
      ),
      
      # button to actually train model
      actionButton(
        inputId = "train_model",
        label = "Train Model"
      ),
      
      verbatimTextOutput("model_summary")
      
    ),
    
    # tab with trained model performance stats to compare parameter impact
    tabPanel(
      "Model Results",
      
      h3("Model Performance"),
      
      fluidRow(
        column(4, h4("RMSE (Good = <5)"), textOutput("rmse")),
        column(4, h4("MAE (Good = <5)"), textOutput("mae")),
        column(4, h4("R-squared (Good = >0.5)"), textOutput("r_squared"))
      ),
      
      # performance visualization
      h3("Actual vs. Predicted Motor UPDRS"),
      plotOutput("prediction_plot"),
      
      h3("Vocal Biomarker Feature Importance"),
      plotOutput("importance_plot")
    )
    
  )
)

# -----------------------------
# SERVER
# -----------------------------

server <- function(input, output, session) {
  
  # table showing participant data from dataset
  output$data_table <- renderDT({
    
    datatable(
      PDdata,
      options = list(
        pageLength = 15,
        scrollX = TRUE
      )
    )
    
  })
  
  # tot recordings
  output$recording_count <- renderText({
    nrow(PDdata)
  })
  
  # tot paticipants
  output$participant_count <- renderText({
    n_distinct(PDdata$subject_id)
  })
  
  # tot predictive vars
  output$predictor_count <- renderText({
    length(vocal_variables)
  })
  
  # plotting updrs motor scores for all participants
  output$motor_distribution <- renderPlot({
    ggplot(PDdata, aes(x = motor_updrs)) +
      geom_histogram(binwidth = 2, fill = "blue", color = "white") +
      labs(
        title = "Distribution of Motor UPDRS Scores",
        x = "Motor UPDRS",
        y = "Number of Recordings"
      )
  })
  
  # visualizing corr btwn all variables
  output$correlation_heatmap <- renderPlot({
    ggplot(correlation_data, aes(x = Var1, y = Var2, fill = value)) +
    geom_tile(color = "white") +
    scale_fill_gradient2(
      low = "green",
      mid = "white",
      high = "red",
      midpoint = 0,
      limits = c(-1, 1),
      name = "Correlation"
    ) +
    labs(
      title = "Correlation Between Vocal Biomarkers and Motor UPDRS",
      x = "",
      y = ""
    ) +
    theme_minimal() +
    theme(
      axis.text.x = element_text(angle = 45, hjust = 1, size = 8),
      axis.text.y = element_text(size = 8),
      panel.grid = element_blank()
    ) +
    coord_fixed()
  })
  
  # training model w/ button press & tweaked parameters
  trained_model <- eventReactive(input$train_model, {
    
    # rf model
    ranger(
      motor_updrs ~ .,
      data = training_data,
      num.trees = input$num_trees,
      mtry = input$mtry,
      min.node.size = input$min_node_size,
      importance = "permutation"
    )
    
  })
  
  # getting results from training
  predictions <- eventReactive(input$train_model, {
    
    predict(
      trained_model(),
      data = testing_data |> select(-motor_updrs)
    )$predictions
    
  })
  
  prediction_results <- eventReactive(input$train_model, {
    
    data.frame(
      actual = testing_data$motor_updrs,
      predicted = predictions()
    )
    
  })
  
  model_metrics <- eventReactive(input$train_model, {
    
    results <- prediction_results()
    
    rmse <- sqrt(mean((results$actual - results$predicted)^2))
    
    mae <- mean(abs(results$actual - results$predicted))
    
    r_squared <- 1 - (
      sum((results$actual - results$predicted)^2) /
        sum((results$actual - mean(results$actual))^2)
    )
    
    list(
      rmse = rmse,
      mae = mae,
      r_squared = r_squared
    )
    
  })
  
  output$rmse <- renderText({
    round(model_metrics()$rmse, 3)
  })
  
  output$mae <- renderText({
    round(model_metrics()$mae, 3)
  })
  
  output$r_squared <- renderText({
    round(model_metrics()$r_squared, 3)
  })
  
  output$model_summary <- renderPrint({
    summary(trained_model())
  })
  
  # visualizing predictions
  output$prediction_plot <- renderPlot({
    
    results <- prediction_results()
    
    ggplot(results, aes(x = actual, y = predicted)) +
      geom_point(alpha = 0.5, color = "blue") +
      geom_abline(
        slope = 1,
        intercept = 0,
        linetype = "dashed",
        color = "red"
      ) +
      labs(
        title = "Actual vs. Predicted Motor UPDRS",
        x = "Actual Motor UPDRS",
        y = "Predicted Motor UPDRS"
      ) +
      theme_minimal()
  })
  
  output$importance_plot <- renderPlot({
    
    importance_data <- data.frame(
      variable = names(trained_model()$variable.importance),
      importance = trained_model()$variable.importance
    )
    
    ggplot(
      importance_data,
      aes(x = reorder(variable, importance), y = importance)
    ) +
      geom_col(fill = "blue") +
      coord_flip() +
      labs(
        title = "Random Forest Feature Importance",
        x = "Vocal Biomarker",
        y = "Permutation Importance"
      ) +
      theme_minimal()
  })
  
}

# -----------------------------
# RUN APPLICATION
# -----------------------------

shinyApp(ui = ui, server = server)
